"""Trace collection listener for orchestrating trace collection."""

from collections.abc import Callable
from datetime import datetime, timezone
from functools import wraps
import os
from typing import Any, ClassVar
import uuid

from pydantic import BaseModel
from typing_extensions import Self

from crewai.auth.token import AuthError, get_auth_token
from crewai.events.base_event_listener import BaseEventListener
from crewai.events.base_events import BaseEvent
from crewai.events.event_bus import CrewAIEventsBus
from crewai.events.listeners.tracing.first_time_trace_handler import (
    FirstTimeTraceHandler,
)
from crewai.events.listeners.tracing.trace_batch_manager import TraceBatchManager
from crewai.events.listeners.tracing.types import TraceEvent
from crewai.events.listeners.tracing.utils import (
    is_tracing_enabled_in_context,
    is_tui_mode,
    safe_serialize_to_dict,
    should_auto_collect_first_time_traces,
    should_enable_tracing,
)
from crewai.events.types.a2a_events import (
    A2AAgentCardFetchedEvent,
    A2AArtifactReceivedEvent,
    A2AAuthenticationFailedEvent,
    A2AConnectionErrorEvent,
    A2AConversationCompletedEvent,
    A2AConversationStartedEvent,
    A2ADelegationCompletedEvent,
    A2ADelegationStartedEvent,
    A2AMessageSentEvent,
    A2AParallelDelegationCompletedEvent,
    A2AParallelDelegationStartedEvent,
    A2APollingStartedEvent,
    A2APollingStatusEvent,
    A2APushNotificationReceivedEvent,
    A2APushNotificationRegisteredEvent,
    A2APushNotificationSentEvent,
    A2APushNotificationTimeoutEvent,
    A2AResponseReceivedEvent,
    A2AServerTaskCanceledEvent,
    A2AServerTaskCompletedEvent,
    A2AServerTaskFailedEvent,
    A2AServerTaskStartedEvent,
    A2AStreamingChunkEvent,
    A2AStreamingStartedEvent,
)
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionErrorEvent,
    AgentExecutionStartedEvent,
    LiteAgentExecutionCompletedEvent,
    LiteAgentExecutionErrorEvent,
    LiteAgentExecutionStartedEvent,
)
from crewai.events.types.artifact_events import ArtifactCreatedEvent
from crewai.events.types.crew_events import (
    CrewKickoffCompletedEvent,
    CrewKickoffFailedEvent,
    CrewKickoffStartedEvent,
)
from crewai.events.types.flow_events import (
    ConversationMessageAddedEvent,
    ConversationRouteSelectedEvent,
    FlowCreatedEvent,
    FlowFailedEvent,
    FlowFinishedEvent,
    FlowPausedEvent,
    FlowPlotEvent,
    FlowStartedEvent,
    HumanFeedbackReceivedEvent,
    HumanFeedbackRequestedEvent,
    MethodExecutionFailedEvent,
    MethodExecutionFinishedEvent,
    MethodExecutionPausedEvent,
    MethodExecutionStartedEvent,
)
from crewai.events.types.knowledge_events import (
    KnowledgeQueryCompletedEvent,
    KnowledgeQueryFailedEvent,
    KnowledgeQueryStartedEvent,
    KnowledgeRetrievalCompletedEvent,
    KnowledgeRetrievalStartedEvent,
)
from crewai.events.types.llm_events import (
    LLMCallCompletedEvent,
    LLMCallFailedEvent,
    LLMCallStartedEvent,
)
from crewai.events.types.llm_guardrail_events import (
    LLMGuardrailCompletedEvent,
    LLMGuardrailStartedEvent,
)
from crewai.events.types.memory_events import (
    MemoryQueryCompletedEvent,
    MemoryQueryFailedEvent,
    MemoryQueryStartedEvent,
    MemoryRetrievalCompletedEvent,
    MemoryRetrievalStartedEvent,
    MemorySaveCompletedEvent,
    MemorySaveFailedEvent,
    MemorySaveStartedEvent,
)
from crewai.events.types.observation_events import (
    GoalAchievedEarlyEvent,
    PlanRefinementEvent,
    PlanReplanTriggeredEvent,
    StepObservationCompletedEvent,
    StepObservationFailedEvent,
    StepObservationStartedEvent,
)
from crewai.events.types.reasoning_events import (
    AgentReasoningCompletedEvent,
    AgentReasoningFailedEvent,
    AgentReasoningStartedEvent,
)
from crewai.events.types.skill_events import (
    SkillActivatedEvent,
    SkillDiscoveryCompletedEvent,
    SkillDiscoveryStartedEvent,
    SkillLoadFailedEvent,
    SkillLoadedEvent,
    SkillUsedEvent,
)
from crewai.events.types.system_events import SignalEvent, on_signal
from crewai.events.types.task_events import (
    TaskCompletedEvent,
    TaskFailedEvent,
    TaskStartedEvent,
)
from crewai.events.types.tool_usage_events import (
    ToolFailureDetectedEvent,
    ToolUsageErrorEvent,
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
)
from crewai.events.utils.console_formatter import ConsoleFormatter
from crewai.version import get_crewai_version


# Listed by name: other settings, such as ``mcps`` or ``embedder``, can hold keys.
_AGENT_SETTINGS = {
    "allow_code_execution",
    "allow_delegation",
    "apps",
    "artifacts",
    "cache",
    "code_execution_mode",
    "conversational",
    "date_format",
    "from_repository",
    "guardrail_max_retries",
    "inject_date",
    "max_execution_time",
    "max_iter",
    "max_iterations",
    "max_reasoning_attempts",
    "max_retry_limit",
    "max_rpm",
    "max_tokens",
    "multimodal",
    "planning",
    "prompt_template",
    "reasoning",
    "respect_context_window",
    "response_template",
    "state_token_budget",
    "system_template",
    "tool_failure_policy",
    "tools_requiring_approval",
    "use_better_compaction",
    "use_stop_words",
    "use_system_prompt",
    "verbose",
}
_PLANNING_SETTINGS = {
    "max_attempts",
    "max_replans",
    "max_step_iterations",
    "max_steps",
    "observe_steps",
    "plan_prompt",
    "reasoning_effort",
    "refine_prompt",
    "step_timeout",
    "system_prompt",
}


def _settings(obj: Any, names: set[str], llms: tuple[str, ...]) -> dict[str, Any]:
    settings: dict[str, Any] = obj.model_dump(
        mode="json", include=names, exclude_none=True
    )
    for name in llms:
        llm = getattr(obj, name, None)
        model = getattr(llm, "model", llm)
        if isinstance(model, str):
            settings[name] = model
    return settings


def _agent_settings(agent: Any) -> dict[str, Any]:
    """How an agent is set up, with its models by name."""
    llms = ("llm", "function_calling_llm", "router_llm")
    settings = _settings(agent, _AGENT_SETTINGS, llms)
    if planning := getattr(agent, "planning_config", None):
        settings["planning_config"] = _settings(planning, _PLANNING_SETTINGS, ("llm",))
    if choices := getattr(agent, "llm_choices", None):
        settings["llm_choices"] = [
            _settings(choice, {"use_when"}, ("llm",)) for choice in choices
        ]
    return settings


class TraceCollectionListener(BaseEventListener):
    """Trace collection listener that orchestrates trace collection."""

    complex_events: ClassVar[list[str]] = [
        "task_started",
        "task_completed",
        "llm_call_started",
        "llm_call_completed",
        "agent_execution_started",
        "agent_execution_completed",
    ]

    _instance: Self | None = None
    _initialized: bool = False
    _listeners_setup: bool = False

    def __new__(cls, batch_manager: TraceBatchManager | None = None) -> Self:
        """Create or return singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        batch_manager: TraceBatchManager | None = None,
        formatter: ConsoleFormatter | None = None,
    ) -> None:
        """Initialize trace collection listener.

        Args:
            batch_manager: Optional trace batch manager instance.
            formatter: Optional console formatter for output.
        """
        if self._initialized:
            return

        super().__init__()
        self.batch_manager = batch_manager or TraceBatchManager()
        self._initialized = True
        self.first_time_handler = FirstTimeTraceHandler()
        self.formatter = formatter
        self.memory_retrieval_in_progress = False
        self.memory_save_in_progress = False

        if self.first_time_handler.initialize_for_first_time_user():
            self.first_time_handler.set_batch_manager(self.batch_manager)

    def _check_authenticated(self) -> bool:
        """Check if tracing should be enabled."""
        try:
            # Matches the batch manager's client, which never renews the login.
            return bool(get_auth_token(refresh=False))
        except AuthError:
            return False

    def _get_user_context(self) -> dict[str, str]:
        """Extract user context for tracing."""
        return {
            "user_id": os.getenv("CREWAI_USER_ID", "anonymous"),
            "organization_id": os.getenv("CREWAI_ORG_ID", ""),
            "session_id": str(uuid.uuid4()),
            "trace_id": str(uuid.uuid4()),
        }

    def _on(
        self, event_bus: CrewAIEventsBus, event_type: type[BaseEvent]
    ) -> Callable[[Callable[[Any, Any], None]], Callable[[Any, Any], None]]:
        from crewai.execution import get_execution_uuid

        def register(handler: Callable[[Any, Any], None]) -> Callable[[Any, Any], None]:
            @wraps(handler)
            def legacy_handler(source: Any, event: Any) -> None:
                # Kickoff owns the new session or explicitly disabled tracing.
                if get_execution_uuid() is None:
                    handler(source, event)

            event_bus.on(event_type)(legacy_handler)
            return legacy_handler

        return register

    def setup_listeners(self, crewai_event_bus: CrewAIEventsBus) -> None:
        """Setup event listeners - delegates to specific handlers.

        Args:
            crewai_event_bus: The event bus to register listeners on.
        """
        if self._listeners_setup:
            return

        # Skip registration entirely if tracing is disabled and not first-time user
        # This avoids overhead of 50+ handler registrations when tracing won't be used
        # Also check is_tracing_enabled_in_context() so per-run overrides (Crew(tracing=True)) still work
        if (
            not should_enable_tracing()
            and not is_tracing_enabled_in_context()
            and not should_auto_collect_first_time_traces()
            and not is_tui_mode()
        ):
            return

        self._register_flow_event_handlers(crewai_event_bus)
        self._register_context_event_handlers(crewai_event_bus)
        self._register_action_event_handlers(crewai_event_bus)
        self._register_a2a_event_handlers(crewai_event_bus)
        self._register_system_event_handlers(crewai_event_bus)

        self._listeners_setup = True

    def _register_flow_event_handlers(self, event_bus: CrewAIEventsBus) -> None:
        """Register handlers for flow events."""

        @self._on(event_bus, FlowCreatedEvent)
        def on_flow_created(source: Any, event: FlowCreatedEvent) -> None:
            pass

        @self._on(event_bus, FlowStartedEvent)
        def on_flow_started(source: Any, event: FlowStartedEvent) -> None:
            # Only the first execution to open the session batch owns it. A flow
            # that starts while a batch already exists is nested -- inside a crew
            # (e.g. an agent's Flow-based executor), a conversational Flow, or a
            # parent flow -- and must NOT re-claim ownership. Re-claiming would
            # mark batch_owner_type="flow" and cause the nested flow to finalize
            # the parent's batch prematurely when it completes.
            if not self.batch_manager.is_batch_initialized():
                self._initialize_flow_batch(source, event)
            self._handle_trace_event("flow_started", source, event)

        @self._on(event_bus, MethodExecutionStartedEvent)
        def on_method_started(source: Any, event: MethodExecutionStartedEvent) -> None:
            self._handle_trace_event("method_execution_started", source, event)

        @self._on(event_bus, MethodExecutionFinishedEvent)
        def on_method_finished(
            source: Any, event: MethodExecutionFinishedEvent
        ) -> None:
            self._handle_trace_event("method_execution_finished", source, event)

        @self._on(event_bus, MethodExecutionFailedEvent)
        def on_method_failed(source: Any, event: MethodExecutionFailedEvent) -> None:
            self._handle_trace_event("method_execution_failed", source, event)

        # Registered through `_on`, like every other handler here: while a kickoff
        # owns an execution uuid the OTEL session records these events (see
        # `telemetry/tracing/handlers.py`) and this legacy collector stays idle.

        @self._on(event_bus, MethodExecutionPausedEvent)
        def on_method_paused(source: Any, event: MethodExecutionPausedEvent) -> None:
            """Collect a method pausing for human feedback, whole."""
            self._handle_action_event("method_execution_paused", source, event)

        @self._on(event_bus, HumanFeedbackRequestedEvent)
        def on_human_feedback_requested(
            source: Any, event: HumanFeedbackRequestedEvent
        ) -> None:
            """Collect what the reviewer was shown when a gate asked for feedback."""
            self._handle_action_event("human_feedback_requested", source, event)

        @self._on(event_bus, HumanFeedbackReceivedEvent)
        def on_human_feedback_received(
            source: Any, event: HumanFeedbackReceivedEvent
        ) -> None:
            """Collect the reviewer's answer and where the flow routed on it."""
            self._handle_action_event("human_feedback_received", source, event)

        @self._on(event_bus, FlowPausedEvent)
        def on_flow_paused(source: Any, event: FlowPausedEvent) -> None:
            """Collect a flow pausing (a gate or an explicit pause), whole."""
            self._handle_action_event("flow_paused", source, event)

        @self._on(event_bus, ConversationMessageAddedEvent)
        def on_conversation_message_added(
            source: Any, event: ConversationMessageAddedEvent
        ) -> None:
            self._handle_action_event("conversation_message_added", source, event)

        @self._on(event_bus, ConversationRouteSelectedEvent)
        def on_conversation_route_selected(
            source: Any, event: ConversationRouteSelectedEvent
        ) -> None:
            self._handle_action_event("conversation_route_selected", source, event)

        @self._on(event_bus, FlowFinishedEvent)
        def on_flow_finished(source: Any, event: FlowFinishedEvent) -> None:
            self._handle_trace_event("flow_finished", source, event)

        @self._on(event_bus, FlowFailedEvent)
        def on_flow_failed(source: Any, event: FlowFailedEvent) -> None:
            self._handle_trace_event("flow_failed", source, event)

        @self._on(event_bus, FlowPlotEvent)
        def on_flow_plot(source: Any, event: FlowPlotEvent) -> None:
            self._handle_action_event("flow_plot", source, event)

    def _register_context_event_handlers(self, event_bus: CrewAIEventsBus) -> None:
        """Register handlers for context events (start/end)."""

        @self._on(event_bus, CrewKickoffStartedEvent)
        def on_crew_started(source: Any, event: CrewKickoffStartedEvent) -> None:
            # Nested crew inside Flow.kickoff: never claim an existing flow session batch.
            if not self._nested_in_flow_execution() and (
                not self.batch_manager.is_batch_initialized()
            ):
                self._initialize_crew_batch(source, event)
            self._handle_trace_event("crew_kickoff_started", source, event)

        @self._on(event_bus, CrewKickoffCompletedEvent)
        def on_crew_completed(source: Any, event: CrewKickoffCompletedEvent) -> None:
            self._handle_trace_event("crew_kickoff_completed", source, event)
            if self._should_defer_session_finalization():
                return
            if self._nested_in_flow_execution():
                return
            if self.batch_manager.batch_owner_type == "crew":
                if is_tui_mode():
                    if self.first_time_handler.is_first_time:
                        self.first_time_handler.mark_events_collected()
                    elif is_tracing_enabled_in_context() or should_enable_tracing():
                        self.batch_manager.finalize_batch()
                    return
                if self.first_time_handler.is_first_time:
                    self.first_time_handler.mark_events_collected()
                    self.first_time_handler.handle_execution_completion()
                else:
                    self.batch_manager.finalize_batch()

        @self._on(event_bus, CrewKickoffFailedEvent)
        def on_crew_failed(source: Any, event: CrewKickoffFailedEvent) -> None:
            self._handle_trace_event("crew_kickoff_failed", source, event)
            if self._should_defer_session_finalization():
                return
            if self._nested_in_flow_execution():
                return
            if is_tui_mode():
                if self.first_time_handler.is_first_time:
                    self.first_time_handler.mark_events_collected()
                elif is_tracing_enabled_in_context() or should_enable_tracing():
                    self.batch_manager.finalize_batch()
                return
            if self.first_time_handler.is_first_time:
                self.first_time_handler.mark_events_collected()
                self.first_time_handler.handle_execution_completion()
            elif self.batch_manager.batch_owner_type == "crew":
                self.batch_manager.finalize_batch()

        @self._on(event_bus, TaskStartedEvent)
        def on_task_started(source: Any, event: TaskStartedEvent) -> None:
            self._handle_trace_event("task_started", source, event)

        @self._on(event_bus, TaskCompletedEvent)
        def on_task_completed(source: Any, event: TaskCompletedEvent) -> None:
            self._handle_trace_event("task_completed", source, event)

        @self._on(event_bus, TaskFailedEvent)
        def on_task_failed(source: Any, event: TaskFailedEvent) -> None:
            self._handle_trace_event("task_failed", source, event)

        @self._on(event_bus, AgentExecutionStartedEvent)
        def on_agent_started(source: Any, event: AgentExecutionStartedEvent) -> None:
            self._handle_trace_event("agent_execution_started", source, event)

        @self._on(event_bus, AgentExecutionCompletedEvent)
        def on_agent_completed(
            source: Any, event: AgentExecutionCompletedEvent
        ) -> None:
            self._handle_trace_event("agent_execution_completed", source, event)

        @self._on(event_bus, LiteAgentExecutionStartedEvent)
        def on_lite_agent_started(
            source: Any, event: LiteAgentExecutionStartedEvent
        ) -> None:
            self._handle_trace_event("lite_agent_execution_started", source, event)

        @self._on(event_bus, LiteAgentExecutionCompletedEvent)
        def on_lite_agent_completed(
            source: Any, event: LiteAgentExecutionCompletedEvent
        ) -> None:
            self._handle_trace_event("lite_agent_execution_completed", source, event)

        @self._on(event_bus, LiteAgentExecutionErrorEvent)
        def on_lite_agent_error(
            source: Any, event: LiteAgentExecutionErrorEvent
        ) -> None:
            self._handle_trace_event("lite_agent_execution_error", source, event)

        @self._on(event_bus, AgentExecutionErrorEvent)
        def on_agent_error(source: Any, event: AgentExecutionErrorEvent) -> None:
            self._handle_trace_event("agent_execution_error", source, event)

        @self._on(event_bus, LLMGuardrailStartedEvent)
        def on_guardrail_started(source: Any, event: LLMGuardrailStartedEvent) -> None:
            self._handle_trace_event("llm_guardrail_started", source, event)

        @self._on(event_bus, LLMGuardrailCompletedEvent)
        def on_guardrail_completed(
            source: Any, event: LLMGuardrailCompletedEvent
        ) -> None:
            self._handle_trace_event("llm_guardrail_completed", source, event)

    def _register_action_event_handlers(self, event_bus: CrewAIEventsBus) -> None:
        """Register handlers for action events (LLM calls, tool usage)."""

        @self._on(event_bus, LLMCallStartedEvent)
        def on_llm_call_started(source: Any, event: LLMCallStartedEvent) -> None:
            self._handle_action_event("llm_call_started", source, event)

        @self._on(event_bus, LLMCallCompletedEvent)
        def on_llm_call_completed(source: Any, event: LLMCallCompletedEvent) -> None:
            self._handle_action_event("llm_call_completed", source, event)

        @self._on(event_bus, LLMCallFailedEvent)
        def on_llm_call_failed(source: Any, event: LLMCallFailedEvent) -> None:
            self._handle_action_event("llm_call_failed", source, event)

        @self._on(event_bus, ToolUsageStartedEvent)
        def on_tool_started(source: Any, event: ToolUsageStartedEvent) -> None:
            self._handle_action_event("tool_usage_started", source, event)

        @self._on(event_bus, ToolUsageFinishedEvent)
        def on_tool_finished(source: Any, event: ToolUsageFinishedEvent) -> None:
            self._handle_action_event("tool_usage_finished", source, event)

        @self._on(event_bus, ToolUsageErrorEvent)
        def on_tool_error(source: Any, event: ToolUsageErrorEvent) -> None:
            self._handle_action_event("tool_usage_error", source, event)

        @self._on(event_bus, ToolFailureDetectedEvent)
        def on_tool_failure_detected(
            source: Any, event: ToolFailureDetectedEvent
        ) -> None:
            self._handle_action_event("tool_failure_detected", source, event)

        @self._on(event_bus, MemoryQueryStartedEvent)
        def on_memory_query_started(
            source: Any, event: MemoryQueryStartedEvent
        ) -> None:
            self._handle_action_event("memory_query_started", source, event)

        @self._on(event_bus, MemoryQueryCompletedEvent)
        def on_memory_query_completed(
            source: Any, event: MemoryQueryCompletedEvent
        ) -> None:
            self._handle_action_event("memory_query_completed", source, event)

        @self._on(event_bus, MemoryQueryFailedEvent)
        def on_memory_query_failed(source: Any, event: MemoryQueryFailedEvent) -> None:
            self._handle_action_event("memory_query_failed", source, event)
            if self.formatter and self.memory_retrieval_in_progress:
                self.formatter.handle_memory_query_failed(
                    event.error,
                    event.source_type or "memory",
                )

        @self._on(event_bus, MemorySaveStartedEvent)
        def on_memory_save_started(source: Any, event: MemorySaveStartedEvent) -> None:
            self._handle_action_event("memory_save_started", source, event)
            if self.formatter:
                if self.memory_save_in_progress:
                    return

                self.memory_save_in_progress = True

                self.formatter.handle_memory_save_started()

        @self._on(event_bus, MemorySaveCompletedEvent)
        def on_memory_save_completed(
            source: Any, event: MemorySaveCompletedEvent
        ) -> None:
            self._handle_action_event("memory_save_completed", source, event)
            if self.formatter:
                if not self.memory_save_in_progress:
                    return

                self.memory_save_in_progress = False

                self.formatter.handle_memory_save_completed(
                    event.save_time_ms,
                    event.source_type or "memory",
                )

        @self._on(event_bus, MemorySaveFailedEvent)
        def on_memory_save_failed(source: Any, event: MemorySaveFailedEvent) -> None:
            self._handle_action_event("memory_save_failed", source, event)
            if self.formatter and self.memory_save_in_progress:
                self.formatter.handle_memory_save_failed(
                    event.error,
                    event.source_type or "memory",
                )

        @self._on(event_bus, MemoryRetrievalStartedEvent)
        def on_memory_retrieval_started(
            source: Any, event: MemoryRetrievalStartedEvent
        ) -> None:
            if self.formatter:
                if self.memory_retrieval_in_progress:
                    return

                self.memory_retrieval_in_progress = True

                self.formatter.handle_memory_retrieval_started()

        @self._on(event_bus, MemoryRetrievalCompletedEvent)
        def on_memory_retrieval_completed(
            source: Any, event: MemoryRetrievalCompletedEvent
        ) -> None:
            if self.formatter:
                if not self.memory_retrieval_in_progress:
                    return

                self.memory_retrieval_in_progress = False
                self.formatter.handle_memory_retrieval_completed(
                    event.memory_content,
                    event.retrieval_time_ms,
                )

        @self._on(event_bus, AgentReasoningStartedEvent)
        def on_agent_reasoning_started(
            source: Any, event: AgentReasoningStartedEvent
        ) -> None:
            self._handle_action_event("agent_reasoning_started", source, event)

        @self._on(event_bus, AgentReasoningCompletedEvent)
        def on_agent_reasoning_completed(
            source: Any, event: AgentReasoningCompletedEvent
        ) -> None:
            self._handle_action_event("agent_reasoning_completed", source, event)

        @self._on(event_bus, AgentReasoningFailedEvent)
        def on_agent_reasoning_failed(
            source: Any, event: AgentReasoningFailedEvent
        ) -> None:
            self._handle_action_event("agent_reasoning_failed", source, event)

        @self._on(event_bus, StepObservationStartedEvent)
        def on_step_observation_started(
            source: Any, event: StepObservationStartedEvent
        ) -> None:
            self._handle_action_event("step_observation_started", source, event)

        @self._on(event_bus, StepObservationCompletedEvent)
        def on_step_observation_completed(
            source: Any, event: StepObservationCompletedEvent
        ) -> None:
            self._handle_action_event("step_observation_completed", source, event)

        @self._on(event_bus, StepObservationFailedEvent)
        def on_step_observation_failed(
            source: Any, event: StepObservationFailedEvent
        ) -> None:
            self._handle_action_event("step_observation_failed", source, event)

        @self._on(event_bus, PlanRefinementEvent)
        def on_plan_refinement(source: Any, event: PlanRefinementEvent) -> None:
            self._handle_action_event("plan_refinement", source, event)

        @self._on(event_bus, PlanReplanTriggeredEvent)
        def on_plan_replan_triggered(
            source: Any, event: PlanReplanTriggeredEvent
        ) -> None:
            self._handle_action_event("plan_replan_triggered", source, event)

        @self._on(event_bus, GoalAchievedEarlyEvent)
        def on_goal_achieved_early(source: Any, event: GoalAchievedEarlyEvent) -> None:
            self._handle_action_event("goal_achieved_early", source, event)

        @self._on(event_bus, KnowledgeRetrievalStartedEvent)
        def on_knowledge_retrieval_started(
            source: Any, event: KnowledgeRetrievalStartedEvent
        ) -> None:
            self._handle_action_event("knowledge_retrieval_started", source, event)

        @self._on(event_bus, KnowledgeRetrievalCompletedEvent)
        def on_knowledge_retrieval_completed(
            source: Any, event: KnowledgeRetrievalCompletedEvent
        ) -> None:
            self._handle_action_event("knowledge_retrieval_completed", source, event)

        @self._on(event_bus, KnowledgeQueryStartedEvent)
        def on_knowledge_query_started(
            source: Any, event: KnowledgeQueryStartedEvent
        ) -> None:
            self._handle_action_event("knowledge_query_started", source, event)

        @self._on(event_bus, KnowledgeQueryCompletedEvent)
        def on_knowledge_query_completed(
            source: Any, event: KnowledgeQueryCompletedEvent
        ) -> None:
            self._handle_action_event("knowledge_query_completed", source, event)

        @self._on(event_bus, KnowledgeQueryFailedEvent)
        def on_knowledge_query_failed(
            source: Any, event: KnowledgeQueryFailedEvent
        ) -> None:
            self._handle_action_event("knowledge_query_failed", source, event)

        @self._on(event_bus, SkillDiscoveryStartedEvent)
        def on_skill_discovery_started(
            source: Any, event: SkillDiscoveryStartedEvent
        ) -> None:
            self._handle_action_event("skill_discovery_started", source, event)

        @self._on(event_bus, SkillDiscoveryCompletedEvent)
        def on_skill_discovery_completed(
            source: Any, event: SkillDiscoveryCompletedEvent
        ) -> None:
            self._handle_action_event("skill_discovery_completed", source, event)

        @self._on(event_bus, SkillLoadedEvent)
        def on_skill_loaded(source: Any, event: SkillLoadedEvent) -> None:
            self._handle_action_event("skill_loaded", source, event)

        @self._on(event_bus, SkillActivatedEvent)
        def on_skill_activated(source: Any, event: SkillActivatedEvent) -> None:
            self._handle_action_event("skill_activated", source, event)

        @self._on(event_bus, SkillLoadFailedEvent)
        def on_skill_load_failed(source: Any, event: SkillLoadFailedEvent) -> None:
            self._handle_action_event("skill_load_failed", source, event)

        @self._on(event_bus, SkillUsedEvent)
        def on_skill_used(source: Any, event: SkillUsedEvent) -> None:
            # The other five describe setup; this is the only one that says a
            # skill was actually used, and the only one that re-fires per
            # execution. Without it a trace cannot attribute usage to a task.
            self._handle_action_event("skill_used", source, event)

        @self._on(event_bus, ArtifactCreatedEvent)
        def on_artifact_created(source: Any, event: ArtifactCreatedEvent) -> None:
            self._handle_action_event("artifact_created", source, event)

    def _register_a2a_event_handlers(self, event_bus: CrewAIEventsBus) -> None:
        """Register handlers for A2A (Agent-to-Agent) events."""

        @self._on(event_bus, A2ADelegationStartedEvent)
        def on_a2a_delegation_started(
            source: Any, event: A2ADelegationStartedEvent
        ) -> None:
            self._handle_action_event("a2a_delegation_started", source, event)

        @self._on(event_bus, A2ADelegationCompletedEvent)
        def on_a2a_delegation_completed(
            source: Any, event: A2ADelegationCompletedEvent
        ) -> None:
            self._handle_action_event("a2a_delegation_completed", source, event)

        @self._on(event_bus, A2AConversationStartedEvent)
        def on_a2a_conversation_started(
            source: Any, event: A2AConversationStartedEvent
        ) -> None:
            self._handle_action_event("a2a_conversation_started", source, event)

        @self._on(event_bus, A2AMessageSentEvent)
        def on_a2a_message_sent(source: Any, event: A2AMessageSentEvent) -> None:
            self._handle_action_event("a2a_message_sent", source, event)

        @self._on(event_bus, A2AResponseReceivedEvent)
        def on_a2a_response_received(
            source: Any, event: A2AResponseReceivedEvent
        ) -> None:
            self._handle_action_event("a2a_response_received", source, event)

        @self._on(event_bus, A2AConversationCompletedEvent)
        def on_a2a_conversation_completed(
            source: Any, event: A2AConversationCompletedEvent
        ) -> None:
            self._handle_action_event("a2a_conversation_completed", source, event)

        @self._on(event_bus, A2APollingStartedEvent)
        def on_a2a_polling_started(source: Any, event: A2APollingStartedEvent) -> None:
            self._handle_action_event("a2a_polling_started", source, event)

        @self._on(event_bus, A2APollingStatusEvent)
        def on_a2a_polling_status(source: Any, event: A2APollingStatusEvent) -> None:
            self._handle_action_event("a2a_polling_status", source, event)

        @self._on(event_bus, A2APushNotificationRegisteredEvent)
        def on_a2a_push_notification_registered(
            source: Any, event: A2APushNotificationRegisteredEvent
        ) -> None:
            self._handle_action_event("a2a_push_notification_registered", source, event)

        @self._on(event_bus, A2APushNotificationReceivedEvent)
        def on_a2a_push_notification_received(
            source: Any, event: A2APushNotificationReceivedEvent
        ) -> None:
            self._handle_action_event("a2a_push_notification_received", source, event)

        @self._on(event_bus, A2APushNotificationSentEvent)
        def on_a2a_push_notification_sent(
            source: Any, event: A2APushNotificationSentEvent
        ) -> None:
            self._handle_action_event("a2a_push_notification_sent", source, event)

        @self._on(event_bus, A2APushNotificationTimeoutEvent)
        def on_a2a_push_notification_timeout(
            source: Any, event: A2APushNotificationTimeoutEvent
        ) -> None:
            self._handle_action_event("a2a_push_notification_timeout", source, event)

        @self._on(event_bus, A2AStreamingStartedEvent)
        def on_a2a_streaming_started(
            source: Any, event: A2AStreamingStartedEvent
        ) -> None:
            self._handle_action_event("a2a_streaming_started", source, event)

        @self._on(event_bus, A2AStreamingChunkEvent)
        def on_a2a_streaming_chunk(source: Any, event: A2AStreamingChunkEvent) -> None:
            self._handle_action_event("a2a_streaming_chunk", source, event)

        @self._on(event_bus, A2AAgentCardFetchedEvent)
        def on_a2a_agent_card_fetched(
            source: Any, event: A2AAgentCardFetchedEvent
        ) -> None:
            self._handle_action_event("a2a_agent_card_fetched", source, event)

        @self._on(event_bus, A2AAuthenticationFailedEvent)
        def on_a2a_authentication_failed(
            source: Any, event: A2AAuthenticationFailedEvent
        ) -> None:
            self._handle_action_event("a2a_authentication_failed", source, event)

        @self._on(event_bus, A2AArtifactReceivedEvent)
        def on_a2a_artifact_received(
            source: Any, event: A2AArtifactReceivedEvent
        ) -> None:
            self._handle_action_event("a2a_artifact_received", source, event)

        @self._on(event_bus, A2AConnectionErrorEvent)
        def on_a2a_connection_error(
            source: Any, event: A2AConnectionErrorEvent
        ) -> None:
            self._handle_action_event("a2a_connection_error", source, event)

        @self._on(event_bus, A2AServerTaskStartedEvent)
        def on_a2a_server_task_started(
            source: Any, event: A2AServerTaskStartedEvent
        ) -> None:
            self._handle_action_event("a2a_server_task_started", source, event)

        @self._on(event_bus, A2AServerTaskCompletedEvent)
        def on_a2a_server_task_completed(
            source: Any, event: A2AServerTaskCompletedEvent
        ) -> None:
            self._handle_action_event("a2a_server_task_completed", source, event)

        @self._on(event_bus, A2AServerTaskCanceledEvent)
        def on_a2a_server_task_canceled(
            source: Any, event: A2AServerTaskCanceledEvent
        ) -> None:
            self._handle_action_event("a2a_server_task_canceled", source, event)

        @self._on(event_bus, A2AServerTaskFailedEvent)
        def on_a2a_server_task_failed(
            source: Any, event: A2AServerTaskFailedEvent
        ) -> None:
            self._handle_action_event("a2a_server_task_failed", source, event)

        @self._on(event_bus, A2AParallelDelegationStartedEvent)
        def on_a2a_parallel_delegation_started(
            source: Any, event: A2AParallelDelegationStartedEvent
        ) -> None:
            self._handle_action_event("a2a_parallel_delegation_started", source, event)

        @self._on(event_bus, A2AParallelDelegationCompletedEvent)
        def on_a2a_parallel_delegation_completed(
            source: Any, event: A2AParallelDelegationCompletedEvent
        ) -> None:
            self._handle_action_event(
                "a2a_parallel_delegation_completed", source, event
            )

    def _register_system_event_handlers(self, event_bus: CrewAIEventsBus) -> None:
        """Register handlers for system signal events (SIGTERM, SIGINT, etc.)."""

        @on_signal
        def handle_signal(source: Any, event: SignalEvent) -> None:
            """Flush trace batch on system signals to prevent data loss."""
            if not self.batch_manager.is_batch_initialized():
                return
            # Multi-turn flows defer batch finalization to finalize_session_traces().
            if self._should_defer_session_finalization():
                return
            self.batch_manager.finalize_batch()

    @staticmethod
    def _is_inside_active_flow_context() -> bool:
        """True when ``kickoff_async`` has set ``current_flow_id`` (nested crew)."""
        from crewai.flow.flow_context import current_flow_id

        return current_flow_id.get() is not None

    def _should_defer_session_finalization(self) -> bool:
        """True when the active trace belongs to a deferred flow session."""
        from crewai.flow.flow_context import current_flow_defer_trace_finalization

        return (
            self.batch_manager.defer_session_finalization
            or current_flow_defer_trace_finalization.get()
        )

    def _flow_owns_trace_batch(self) -> bool:
        """True when an in-flight conversational flow already owns the trace batch."""
        if self.batch_manager.batch_owner_type == "flow":
            return True
        batch = self.batch_manager.current_batch
        if batch is not None:
            return batch.execution_metadata.get("execution_type") == "flow"
        return False

    def _nested_in_flow_execution(self) -> bool:
        """True when a crew runs inside a flow session (context or batch ownership)."""
        return self._is_inside_active_flow_context() or self._flow_owns_trace_batch()

    def _initialize_crew_batch(self, source: Any, event: BaseEvent) -> None:
        """Initialize trace batch.

        Args:
            source: Source object that triggered the event.
            event: Event object containing crew information.
        """
        user_context = self._get_user_context()
        execution_metadata = {
            "crew_name": getattr(event, "crew_name", "Unknown Crew"),
            "execution_start": event.timestamp,
            "crewai_version": get_crewai_version(),
        }

        self.batch_manager.batch_owner_type = "crew"
        self.batch_manager.batch_owner_id = getattr(source, "id", str(uuid.uuid4()))

        self._initialize_batch(user_context, execution_metadata)

    def _try_initialize_flow_batch_from_context(self, event: Any) -> bool:
        """Claim a flow trace batch when an action event fires inside kickoff.

        When ``suppress_flow_events=True`` (infrastructure flows such as
        ``AgentExecutor`` and the memory flows), flow and method lifecycle
        events are not emitted, so the batch is claimed from the flow context
        (``current_flow_id``) to keep LLM/tool events from falling back to an
        implicit crew batch.
        """
        from crewai.flow.flow_context import (
            current_flow_defer_trace_finalization,
            current_flow_id,
            current_flow_name,
        )

        flow_id = current_flow_id.get()
        if flow_id is None:
            return False

        started_at = getattr(event, "timestamp", None) or datetime.now(timezone.utc)
        user_context = self._get_user_context()
        execution_metadata = {
            "flow_name": current_flow_name.get() or "Unknown Flow",
            "execution_start": started_at,
            "crewai_version": get_crewai_version(),
            "execution_type": "flow",
        }
        self.batch_manager.batch_owner_type = "flow"
        self.batch_manager.batch_owner_id = flow_id
        if current_flow_defer_trace_finalization.get():
            self.batch_manager.defer_session_finalization = True
        self._initialize_batch(user_context, execution_metadata)
        return True

    def _initialize_flow_batch(self, source: Any, event: BaseEvent) -> None:
        """Initialize trace batch for Flow execution.

        Args:
            source: Source object that triggered the event.
            event: Event object containing flow information.
        """
        user_context = self._get_user_context()
        execution_metadata = {
            "flow_name": getattr(event, "flow_name", "Unknown Flow"),
            "execution_start": event.timestamp,
            "crewai_version": get_crewai_version(),
            "execution_type": "flow",
        }

        self.batch_manager.batch_owner_type = "flow"
        self.batch_manager.batch_owner_id = getattr(source, "id", str(uuid.uuid4()))

        self._initialize_batch(user_context, execution_metadata)

    def _initialize_batch(
        self, user_context: dict[str, str], execution_metadata: dict[str, Any]
    ) -> None:
        """Initialize trace batch - auto-enable ephemeral for first-time users.

        Args:
            user_context: User context information.
            execution_metadata: Metadata about the execution.
        """
        if self.first_time_handler.is_first_time:
            self.batch_manager.initialize_batch(
                user_context, execution_metadata, use_ephemeral=True
            )
            return

        use_ephemeral = not self._check_authenticated()
        self.batch_manager.initialize_batch(
            user_context, execution_metadata, use_ephemeral=use_ephemeral
        )

    def _handle_trace_event(self, event_type: str, source: Any, event: Any) -> None:
        """Generic handler for context end events.

        Args:
            event_type: Type of the event.
            source: Source object that triggered the event.
            event: Event object.
        """
        self.batch_manager.begin_event_processing()
        try:
            trace_event = self._create_trace_event(event_type, source, event)
            self.batch_manager.add_event(trace_event)
        finally:
            self.batch_manager.end_event_processing()

    def _handle_action_event(self, event_type: str, source: Any, event: Any) -> None:
        """Generic handler for action events (LLM calls, tool usage).

        Args:
            event_type: Type of the event.
            source: Source object that triggered the event.
            event: Event object.
        """
        if not self.batch_manager.is_batch_initialized():
            if self._try_initialize_flow_batch_from_context(event):
                pass
            elif not self._nested_in_flow_execution():
                user_context = self._get_user_context()
                execution_metadata = {
                    "crew_name": getattr(source, "name", "Unknown Crew"),
                    "crewai_version": get_crewai_version(),
                }
                self.batch_manager.batch_owner_type = "crew"
                self.batch_manager.batch_owner_id = getattr(
                    source, "id", str(uuid.uuid4())
                )
                self._initialize_batch(user_context, execution_metadata)

        self.batch_manager.begin_event_processing()
        try:
            trace_event = self._create_trace_event(event_type, source, event)
            self.batch_manager.add_event(trace_event)
        finally:
            self.batch_manager.end_event_processing()

    def _create_trace_event(
        self, event_type: str, source: Any, event: BaseEvent
    ) -> TraceEvent:
        """Create a trace event with ordering information."""
        trace_event = TraceEvent(
            type=event_type,
            timestamp=event.timestamp.isoformat() if event.timestamp else "",
            event_id=event.event_id,
            emission_sequence=event.emission_sequence,
            parent_event_id=event.parent_event_id,
            previous_event_id=event.previous_event_id,
            triggered_by_event_id=event.triggered_by_event_id,
        )

        trace_event.event_data = self._build_event_data(event_type, event, source)

        return trace_event

    def _build_event_data(
        self, event_type: str, event: Any, source: Any
    ) -> dict[str, Any]:
        """Build event data"""
        if event_type not in self.complex_events:
            # Their settings can hold keys, so only what describes them is sent.
            data = safe_serialize_to_dict(event, exclude={"agent", "task"})
            if event_type == "agent_execution_error":
                data["agent_id"] = str(event.agent.id)
                data["agent_role"] = event.agent.role
                data["agent_goal"] = event.agent.goal
                data["agent_backstory"] = event.agent.backstory
                if event.task:
                    data["task_id"] = str(event.task.id)
                    data["task_name"] = event.task.name or event.task.description
            if event_type == "lite_agent_execution_started" and isinstance(
                source, BaseModel
            ):
                data["agent_settings"] = _agent_settings(source)
            return data
        if event_type == "task_started":
            task_name = event.task.name or event.task.description
            task_display_name = (
                task_name[:80] + "..." if len(task_name) > 80 else task_name
            )
            return {
                "task_description": event.task.description,
                "expected_output": event.task.expected_output,
                "task_name": task_name,
                "task_display_name": task_display_name,
                "context": event.context,
                "agent_role": source.agent.role,
                "task_id": str(event.task.id),
            }
        if event_type == "task_completed":
            return {
                "task_description": event.task.description if event.task else None,
                "task_name": event.task.name or event.task.description
                if event.task
                else None,
                "task_id": str(event.task.id) if event.task else None,
                "output_raw": event.output.raw if event.output else None,
                "output_format": str(event.output.output_format)
                if event.output
                else None,
                "agent_role": event.output.agent if event.output else None,
            }
        if event_type == "agent_execution_started":
            return {
                "agent_role": event.agent.role,
                "agent_goal": event.agent.goal,
                "agent_backstory": event.agent.backstory,
                "task_prompt": event.task_prompt,
                "agent_settings": _agent_settings(event.agent),
            }
        if event_type == "agent_execution_completed":
            return {
                "agent_role": event.agent.role,
                "agent_goal": event.agent.goal,
                "agent_backstory": event.agent.backstory,
                "output": event.output,
            }
        if event_type == "llm_call_started":
            event_data = safe_serialize_to_dict(event)
            event_data["task_name"] = event.task_name or getattr(
                event, "task_description", None
            )
            return event_data
        if event_type == "llm_call_completed":
            return safe_serialize_to_dict(event)

        return {
            "event_type": event_type,
            "event": safe_serialize_to_dict(event),
            "source": source,
        }

    def _show_tracing_disabled_message(self) -> None:
        """Show a message when tracing is disabled."""
        from rich.console import Console
        from rich.panel import Panel

        from crewai.events.listeners.tracing.utils import (
            has_user_declined_tracing,
            should_suppress_tracing_messages,
        )

        if should_suppress_tracing_messages():
            return

        console = Console()

        if has_user_declined_tracing():
            message = """Info: Tracing is disabled.

To enable tracing, do any one of these:
• Set tracing=True in your Crew/Flow code
• Set CREWAI_TRACING_ENABLED=true in your project's .env file
• Run: crewai traces enable"""
        else:
            message = """Info: Tracing is disabled.

To enable tracing, do any one of these:
• Set tracing=True in your Crew/Flow code
• Set CREWAI_TRACING_ENABLED=true in your project's .env file
• Run: crewai traces enable"""

        panel = Panel(
            message,
            title="Tracing Status",
            border_style="blue",
            padding=(1, 2),
        )
        console.print(panel)
