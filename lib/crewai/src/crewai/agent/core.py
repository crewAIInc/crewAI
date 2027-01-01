"""Core agent implementation for the CrewAI framework."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Sequence
import concurrent.futures
from contextlib import AbstractContextManager, nullcontext
import contextvars
import inspect
import json
import logging
import os
from pathlib import Path
from threading import Lock
import time
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    NoReturn,
    cast,
)
import warnings

from crewai_core.constants import PICKLE_UNSUPPORTED_MESSAGE
from crewai_core.platform_apps import (
    PlatformAppsUnavailableError,
    UnresolvedPlatformAppsWarning,
)
from crewai_core.printer import set_suppress_console_output
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    model_validator,
)
from pydantic.functional_serializers import PlainSerializer
from typing_extensions import Self, TypeIs

from crewai.agent.llm_routing import (
    LLMChoice,
    copy_for_run,
    has_choice,
    resolve_router_llm,
    routed,
    serialize_router_llm,
    split_choices,
    streaming_like,
)
from crewai.agent.planning_config import PlanningConfig
from crewai.agent.spreadsheet_inputs import (
    SpreadsheetInputs,
    enter_spreadsheet_scope,
    exit_spreadsheet_scope,
    kickoff_input_text,
    read_spreadsheet_inputs,
    task_input_text,
    with_spreadsheet_tools,
)
from crewai.agent.utils import (
    ahandle_knowledge_retrieval,
    apply_training_data,
    build_task_prompt_with_schema,
    format_task_with_context,
    get_knowledge_config,
    handle_knowledge_retrieval,
    prepare_tools,
    process_tool_results,
    save_last_messages,
    validate_max_execution_time,
)
from crewai.agents.agent_builder.base_agent import (
    BaseAgent,
    _serialize_llm_ref,
    _validate_llm_ref,
)
from crewai.agents.agent_executor import AgentExecutor
from crewai.agents.cache.cache_handler import CacheHandler
from crewai.artifacts import Artifact, check_artifact_source, save_output_artifact
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionErrorEvent,
    AgentExecutionStartedEvent,
    LiteAgentExecutionCompletedEvent,
    LiteAgentExecutionErrorEvent,
    LiteAgentExecutionStartedEvent,
)
from crewai.events.types.knowledge_events import (
    KnowledgeQueryCompletedEvent,
    KnowledgeQueryFailedEvent,
    KnowledgeQueryStartedEvent,
)
from crewai.events.types.memory_events import (
    MemoryRetrievalCompletedEvent,
    MemoryRetrievalFailedEvent,
    MemoryRetrievalStartedEvent,
)
from crewai.events.types.skill_events import SkillUsedEvent
from crewai.execution import begin_execution, end_execution
from crewai.hooks.dispatch import HookAborted
from crewai.knowledge.knowledge import Knowledge
from crewai.knowledge.source.base_knowledge_source import BaseKnowledgeSource
from crewai.lite_agent_output import LiteAgentOutput
from crewai.llm_overlay import active as overlay_active
from crewai.llms.base_llm import BaseLLM, count_run_usage, run_usage
from crewai.mcp.config import MCPServerConfig
from crewai.rag.embeddings.types import EmbedderConfig, SavedEmbedderConfig
from crewai.security.fingerprint import Fingerprint
from crewai.skills.loader import list_always_on_files, load_skills
from crewai.skills.models import INSTRUCTIONS, Skill as SkillModel
from crewai.state.checkpoint_config import CheckpointConfig, apply_checkpoint
from crewai.telemetry import Telemetry
from crewai.tools.agent_state import (
    DEFAULT_STATE_TOKEN_BUDGET,
    _answered_call_messages,
    _approval_run_of,
    _with_approval_stand_ins,
)
from crewai.tools.agent_tools.agent_tools import AgentTools
from crewai.tools.tool_failure import (
    ToolExecutionFailedError,
    ToolFailureRecord,
    merge_tool_failures,
    tool_failure_collector,
)
from crewai.types.callback import SerializableCallable
from crewai.types.usage_metrics import UsageMetrics
from crewai.utilities.agent_utils import (
    get_tool_names,
    is_inside_event_loop,
    load_agent_from_repository,
    parse_tools,
    render_text_description_and_args,
)
from crewai.utilities.config import process_config
from crewai.utilities.constants import (
    CREWAI_TRAINED_AGENTS_FILE_ENV,
    TRAINED_AGENTS_DATA_FILE,
    TRAINING_DATA_FILE,
)
from crewai.utilities.converter import Converter, ConverterError
from crewai.utilities.env import get_env_context
from crewai.utilities.guardrail import process_guardrail, serialize_guardrail_for_json
from crewai.utilities.guardrail_types import GuardrailCallable, GuardrailType
from crewai.utilities.i18n import I18N_DEFAULT
from crewai.utilities.input_files import (
    READ_FILE,
    describe_input_files,
    split_files_for_llm,
    with_read_file_tool,
)
from crewai.utilities.llm_utils import create_llm, overlay_llm_for
from crewai.utilities.message_utils import message_content_text, record_run_messages
from crewai.utilities.prompts import Prompts, StandardPromptResult, SystemPromptResult
from crewai.utilities.pydantic_schema_utils import generate_model_description
from crewai.utilities.run_guard import RunAbandonedError, run_scope
from crewai.utilities.string_utils import sanitize_tool_name
from crewai.utilities.token_counter_callback import TokenCalcHandler
from crewai.utilities.training_handler import CrewTrainingHandler


try:
    from crewai.a2a.types import AgentResponseProtocol
except ImportError:
    AgentResponseProtocol = None  # type: ignore[assignment, misc]


if TYPE_CHECKING:
    from crewai_files import FileInput

    from crewai.a2a.config import A2AClientConfig, A2AConfig, A2AServerConfig
    from crewai.agents.agent_builder.base_agent import PlatformAppOrAction
    from crewai.flow.flow import Flow
    from crewai.mcp.tool_resolver import MCPToolResolver
    from crewai.state.runtime import RuntimeState
    from crewai.task import Task
    from crewai.tools.base_tool import BaseTool
    from crewai.tools.structured_tool import CrewStructuredTool
    from crewai.utilities.types import LLMMessage


# Deliberate stops, not transient errors: never swallowed into the
# max_retry_limit loop.
_passthrough_exceptions: tuple[type[Exception], ...] = (
    ToolExecutionFailedError,
    HookAborted,
    RunAbandonedError,
)

_EXECUTOR_CLASS_MAP: dict[str, type] = {
    "AgentExecutor": AgentExecutor,
}
_conversation_flow_lock = Lock()


def _is_resuming_agent_executor(
    executor: AgentExecutor | None,
) -> TypeIs[AgentExecutor]:
    """Type guard: True when the executor is resuming from a checkpoint."""
    return isinstance(executor, AgentExecutor) and executor._resuming


def _validate_executor_class(value: Any) -> Any:
    if getattr(value, "__name__", None) == "CrewAgentExecutor" or (
        isinstance(value, str) and value == "CrewAgentExecutor"
    ):
        raise ValueError(
            "CrewAgentExecutor has been removed. Use "
            "crewai.agents.agent_executor.AgentExecutor."
        )
    if isinstance(value, str):
        cls = _EXECUTOR_CLASS_MAP.get(value)
        if cls is None:
            raise ValueError(f"Unknown executor class: {value}")
        return cls
    return value


def _serialize_executor_class(value: Any) -> str:
    return value.__name__ if isinstance(value, type) else str(value)


def _validate_state_model(value: Any) -> Any:
    # JSON/YAML agents and checkpoints give the state as a JSON Schema.
    if isinstance(value, dict):
        from crewai.utilities.pydantic_schema_utils import create_model_from_schema

        return create_model_from_schema(value)
    return value


_start_run_lock = Lock()


def _task_request(task: Task, context: str | None) -> str:
    """What a task asks for, as the model picking the llm reads it."""
    asked = f"{task.description}\n\nExpected output: {task.expected_output}"
    return f"{asked}\n\nContext: {context}" if context else asked


def _request_index(carried: list[LLMMessage]) -> int:
    """Index of the message that is this turn's request.

    The last ``user`` message, not simply the last one: a caller can hand over
    a conversation that ends in assistant or tool messages -- notably
    ``build_agent_context()``, which appends an agent's private thread after
    the current user turn -- and promoting that tail would make the agent's own
    scratch the task while demoting the real question to history. With no user
    message at all the last one stands in, which is what a single-message
    caller has always got.
    """
    for index in range(len(carried) - 1, -1, -1):
        if carried[index].get("role") == "user":
            return index
    return len(carried) - 1


def _withheld_tool_call_ids(
    messages: list[LLMMessage], tool_names: set[str], artifact_paths: set[str]
) -> frozenset[str]:
    """Ids of the tool calls whose results a conversation must not keep.

    These are calls to a ``keep_across_turns=False`` tool, and reads of a
    deferred artifact that holds one of those tools' results: the reader runs
    under its own name, so only the artifact path it was asked for ties it to
    the withheld tool.
    """
    withheld: set[str] = set()
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            try:
                parsed = (
                    json.loads(arguments) if isinstance(arguments, str) else arguments
                )
            except ValueError:
                parsed = None
            reads_withheld = (
                isinstance(parsed, dict) and parsed.get("file_path") in artifact_paths
            )
            if call.get("id") and (
                function.get("name") in tool_names or reads_withheld
            ):
                withheld.add(call["id"])
    return frozenset(withheld)


def _carries_payload(message: LLMMessage) -> bool:
    """Whether a message says anything the provider needs.

    Text is the usual case, but an assistant turn that only requests tool
    calls, the tool result that answers it, and a turn whose payload is an
    attachment all matter.
    """
    return bool(
        message.get("content")
        or message.get("tool_calls")
        or message.get("tool_call_id")
        or message.get("files")
    )


class Agent(BaseAgent):
    """Represents an agent in a system.

    Each agent has a role, a goal, a backstory, and an optional language model (llm).
    The agent can also have memory, can operate in verbose mode, and can delegate tasks to other agents.

    Attributes:
            agent_executor: The AgentExecutor running this agent.
            role: The role of the agent.
            goal: The objective of the agent.
            backstory: The backstory of the agent.
            knowledge: The knowledge base of the agent.
            config: Dict representation of agent configuration.
            llm: The language model that will run the agent.
            function_calling_llm: The language model that will handle the tool calling for this agent, it overrides the crew function_calling_llm.
            max_iter: Maximum number of iterations for an agent to execute a task.
            max_rpm: Maximum number of requests per minute for the agent execution to be respected.
            verbose: Whether the agent execution should be in verbose mode.
            allow_delegation: Whether the agent is allowed to delegate tasks to other agents.
            tools: Tools at agents disposal
            step_callback: Callback to be executed after each step of the agent execution.
            knowledge_sources: Knowledge sources for the agent.
            embedder: Embedder configuration for the agent.
            apps: List of applications that the agent can access through CrewAI Platform.
            mcps: List of MCP server references for tool integration.
    """

    model_config = ConfigDict()

    _times_executed: int = PrivateAttr(default=0)
    # The construction-time ``llm_overlay`` read happened; see post_init_setup.
    _overlay_read: bool = PrivateAttr(default=False)
    # The llm the agent was declared with, resolved before any overlay read: what
    # an overlay swap is configured like, and what a role outside it runs on.
    _declared_llm: BaseLLM | None = PrivateAttr(default=None)
    # The instance the overlay built and put on ``llm``; any other ``llm`` found
    # there later was assigned by the caller and is the declared one from then on.
    _overlay_built: BaseLLM | None = PrivateAttr(default=None)
    # On the copy a routed run uses: which of llm_choices it got, and what asking cost.
    # Its methods are called through the class: a wrapper on the instance, such as
    # A2A's, is already running around the call.
    _routed_to: str | None = PrivateAttr(default=None)
    _routing_usage: UsageMetrics | None = PrivateAttr(default=None)
    # Whether the request takes a while; None when no decider has been asked.
    _takes_a_while: bool | None = PrivateAttr(default=None)
    # Set while this agent runs a task, and until the worker of one that timed out is
    # done. A task that starts meanwhile runs on a copy.
    _current_run: object | None = PrivateAttr(default=None)
    _mcp_resolver: MCPToolResolver | None = PrivateAttr(default=None)
    _last_messages: list[LLMMessage] = PrivateAttr(default_factory=list)
    _conversation_flow: Any = PrivateAttr(default=None)
    _restored_conversation_state: dict[str, Any] | None = PrivateAttr(default=None)
    _restored_conversation_lineage: RuntimeState | None = PrivateAttr(default=None)
    conversational: bool = Field(
        default=False,
        description="Enable standalone conversations through a Flow session.",
    )
    state: Annotated[
        type[BaseModel] | None,
        BeforeValidator(_validate_state_model),
        PlainSerializer(
            # By field name: the agent's state lists name fields, not aliases.
            lambda model: model.model_json_schema(by_alias=False) if model else None,
            return_type=dict | None,
            when_used="json",
        ),
    ] = Field(
        default=None,
        description=(
            "The model of a conversational agent's state, saved "
            "between turns, shown to the agent and changed with its state tools."
        ),
    )
    agent_hidden_state: list[str] = Field(
        default_factory=list,
        description="State fields the agent can't see or change.",
    )
    agent_readonly_state: list[str] = Field(
        default_factory=list,
        description="State fields the agent sees but can't change.",
    )
    external_editable_state: list[str] = Field(
        default_factory=list,
        description="State fields a caller of a chat turn may set.",
    )
    state_token_budget: int = Field(
        default=DEFAULT_STATE_TOKEN_BUDGET,
        gt=0,
        description=(
            "How large the state the agent is shown may grow, in tokens of "
            "the agent's model (counted by the model when a quick estimate "
            "puts the state over half the budget). Over it, the state tools and "
            "the state listing tell the agent to remove what is finished or "
            "summarize it, and a planning run gives its planner, steps and step "
            "reviewer the start and the end of it."
        ),
    )
    tools_requiring_approval: list[str] = Field(
        default_factory=list,
        description=(
            "Tools that run only after a person approves the call, named with or "
            "without their MCP server prefix. In a conversation turn the agent "
            "pauses for the approval."
        ),
    )
    max_execution_time: int | None = Field(
        default=None,
        description="Maximum execution time in seconds for an agent to execute a task",
    )
    step_callback: SerializableCallable | None = Field(
        default=None,
        description="Callback to be executed after each step of the agent execution.",
    )
    use_system_prompt: bool | None = Field(
        default=True,
        description="Use system prompt for the agent.",
    )
    llm: Annotated[
        str | BaseLLM | None,
        BeforeValidator(_validate_llm_ref),
        PlainSerializer(_serialize_llm_ref, return_type=dict | None, when_used="json"),
    ] = Field(
        description=(
            "Language model that will run the agent. Pass a list of models, lightest "
            "first, or a dictionary of model name to a note on when to use it, to have "
            "one picked for each run."
        ),
        default=None,
    )
    llm_choices: list[LLMChoice] | None = Field(
        default=None,
        description="The models to pick from, set by passing several as llm.",
    )
    router_llm: Annotated[
        str | BaseLLM | None,
        BeforeValidator(_validate_llm_ref),
        AfterValidator(resolve_router_llm),
        PlainSerializer(
            serialize_router_llm, return_type=str | dict | None, when_used="json"
        ),
    ] = Field(
        default=None,
        description=(
            "Model that picks which llm runs, when llm names several. The first llm "
            "by default."
        ),
    )
    function_calling_llm: Annotated[
        str | BaseLLM | None,
        BeforeValidator(_validate_llm_ref),
        PlainSerializer(_serialize_llm_ref, return_type=dict | None, when_used="json"),
    ] = Field(
        description="Language model that will run the agent.",
        default=None,
        deprecated="function_calling_llm is deprecated and will be removed in a future release.",
    )
    system_template: str | None = Field(
        default=None, description="System format for the agent."
    )
    prompt_template: str | None = Field(
        default=None, description="Prompt format for the agent."
    )
    response_template: str | None = Field(
        default=None, description="Response format for the agent."
    )
    allow_code_execution: bool | None = Field(
        default=False,
        deprecated=True,
        description="Deprecated. CodeInterpreterTool is no longer available. Use dedicated sandbox services instead.",
    )
    respect_context_window: bool = Field(
        default=True,
        description="Keep messages under the context window size by summarizing content.",
    )
    use_better_compaction: bool = Field(
        default=True,
        description="Defer oversized tool results to temporary artifacts for bounded reads.",
    )
    max_retry_limit: int = Field(
        default=2,
        description="Maximum number of retries for an agent to execute a task when an error occurs.",
    )
    multimodal: bool = Field(
        default=False,
        deprecated=True,
        description="[DEPRECATED, will be removed in v2.0 - pass files natively.] Whether the agent is multimodal.",
    )
    artifacts: bool = Field(
        default=False,
        description="Give the agent a save_artifact tool to save files to view, download or share.",
    )
    inject_date: bool = Field(
        default=False,
        description="Whether to automatically inject the current date into the agent's prompt.",
    )
    date_format: str = Field(
        default="%Y-%m-%d",
        description="Format string for date when inject_date is enabled.",
    )
    code_execution_mode: Literal["safe", "unsafe"] = Field(
        default="safe",
        deprecated=True,
        description="Deprecated. CodeInterpreterTool is no longer available. Use dedicated sandbox services instead.",
    )
    planning_config: PlanningConfig | None = Field(
        default=None,
        description="Configuration for agent planning before task execution.",
    )
    planning: bool = Field(
        default=False,
        description="Whether the agent should reflect and create a plan before executing a task.",
    )
    reasoning: bool = Field(
        default=False,
        description="[DEPRECATED: Use planning_config instead] Whether the agent should reflect and create a plan before executing a task.",
        deprecated=True,
    )
    max_reasoning_attempts: int | None = Field(
        default=None,
        description="[DEPRECATED: Use planning_config.max_attempts instead] Maximum number of reasoning attempts before executing the task. If None, will try until ready.",
        deprecated=True,
    )
    embedder: SavedEmbedderConfig = Field(
        default=None,
        description="Embedder configuration for the agent.",
    )
    agent_knowledge_context: str | None = Field(
        default=None,
        description="Knowledge context for the agent.",
    )
    crew_knowledge_context: str | None = Field(
        default=None,
        description="Knowledge context for the crew.",
    )
    knowledge_search_query: str | None = Field(
        default=None,
        description="Knowledge search query for the agent dynamically generated by the agent.",
    )
    from_repository: str | None = Field(
        default=None,
        description="The Agent's role to be used from your repository.",
    )
    guardrail: Annotated[
        GuardrailType | None,
        PlainSerializer(
            serialize_guardrail_for_json,
            return_type=str | None,
            when_used="json",
        ),
    ] = Field(
        default=None,
        description="Function or string description of a guardrail to validate agent output",
    )
    guardrail_max_retries: int = Field(
        default=3, description="Maximum number of retries when guardrail fails"
    )
    a2a: (
        list[A2AConfig | A2AServerConfig | A2AClientConfig]
        | A2AConfig
        | A2AServerConfig
        | A2AClientConfig
        | None
    ) = Field(
        default=None,
        description="""
        A2A (Agent-to-Agent) configuration for delegating tasks to remote agents.
        Can be a single A2AConfig/A2AClientConfig/A2AServerConfig, or a list of any number of A2AConfig/A2AClientConfig with a single A2AServerConfig.
        """,
    )
    agent_executor: AgentExecutor | None = Field(
        default=None,
        description="Executor running this agent.",
    )
    executor_class: Annotated[
        type[AgentExecutor],
        BeforeValidator(_validate_executor_class),
        PlainSerializer(_serialize_executor_class, return_type=str, when_used="json"),
    ] = Field(
        default=AgentExecutor,
        description="Class to use for the agent executor. CrewAgentExecutor has been removed.",
    )

    @model_validator(mode="before")
    @classmethod
    def validate_from_repository(cls, v: Any) -> dict[str, Any] | None | Any:
        """Merge repository agent config with provided values before validation."""
        if v is None:
            return v
        # Flatten ``config`` first so a ``from_repository`` set in agents.yaml is
        # seen here, and its config fields override the repository's values.
        # Copy so the caller's mapping keeps its ``config`` key.
        v = process_config(dict(v), cls)
        if from_repository := v.get("from_repository"):
            v = load_agent_from_repository(from_repository) | v
        return split_choices(v)

    @model_validator(mode="after")
    def post_init_setup(self) -> Self:
        """Initialize LLM, executor, code tools, and skills after model creation."""
        if self._overlay_read:
            # A re-validation of an existing instance — the event bus registers
            # an agent in its RuntimeState the first time it emits, which runs
            # this validator again on the same object. The overlay was read when
            # the agent was built (and again by interpolate_inputs if its role
            # changed); reading it once more here would replace an llm the agent
            # already runs on, and drop state set on it such as ``stream``.
            self.llm = create_llm(self.llm)
        else:
            declared = create_llm(self.llm)
            if self.llm_choices and declared:
                first = self.llm_choices[0].llm
                # Restored from a checkpoint, the two are equal but not the same.
                if isinstance(first, BaseLLM) and first.model == declared.model:
                    declared = first
            self._declared_llm = declared
            self.llm = self._resolved_overlay(declared)
            self._overlay_read = True
        if self.function_calling_llm and not isinstance(
            self.function_calling_llm, BaseLLM
        ):
            self.function_calling_llm = create_llm(self.function_calling_llm)

        if not self.agent_executor:
            self._setup_agent_executor()

        if self.allow_code_execution:
            warnings.warn(
                "allow_code_execution is deprecated and will be removed in v2.0. "
                "CodeInterpreterTool is no longer available. "
                "Use dedicated sandbox services like E2B or Modal.",
                DeprecationWarning,
                stacklevel=2,
            )

        self.set_skills()

        if self.reasoning and self.planning_config is None:
            warnings.warn(
                "The 'reasoning' parameter is deprecated. Use 'planning_config=PlanningConfig()' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs: dict[str, int] = {}
            if self.max_reasoning_attempts is not None:
                kwargs["max_attempts"] = self.max_reasoning_attempts
            self.planning_config = PlanningConfig(**kwargs)

        if self.planning and self.planning_config is None:
            # Bare planning=True should be bounded and avoid per-step
            # PlannerObserver LLM calls unless explicitly configured.
            self.planning_config = PlanningConfig(
                reasoning_effort="low",
                max_attempts=1,
            )

        return self

    @model_validator(mode="after")
    def _validate_state_fields(self) -> Self:
        from crewai.flow.conversational import ConversationState

        lists = {
            "agent_hidden_state": self.agent_hidden_state,
            "agent_readonly_state": self.agent_readonly_state,
            "external_editable_state": self.external_editable_state,
        }
        if self.state is None:
            named = [name for name, fields in lists.items() if fields]
            if named:
                raise ValueError(f"{', '.join(named)} needs a state model: set state=")
            return self
        reserved = sorted(
            set(self.state.model_fields).intersection(ConversationState.model_fields)
        )
        if reserved:
            raise ValueError(
                f"state cannot declare the conversation's own fields: {', '.join(reserved)}"
            )
        for name, fields in lists.items():
            unknown = [
                field for field in fields if field not in self.state.model_fields
            ]
            if unknown:
                raise ValueError(
                    f"{name} lists fields the state does not declare: {', '.join(unknown)}"
                )
        return self

    @property
    def planning_enabled(self) -> bool:
        """Check if planning is enabled for this agent."""
        return self.planning_config is not None or self.planning

    def _llm_for_copy(self) -> Any:
        """Inside an ``llm_overlay`` block a copy is built from the declared llm.

        ``Crew.copy`` — ``kickoff_for_each``, ``train``, ``test`` — copies every
        agent before its input is interpolated. Built from the llm this agent
        currently runs on, a copy would record a model the overlay mapped as its
        declared one and never revert on a miss; built from the declared llm, its
        construction resolves the overlay for its own role like any agent built
        inside the block. Outside any block a copy keeps the llm this agent runs
        on.
        """
        if overlay_active.get() is not None:
            declared = self._declared_now()
            if declared is not None:
                return declared
        if self.llm_choices and self.llm is self.llm_choices[0].llm:
            return self.llm_choices
        return self.llm

    def interpolate_inputs(self, inputs: dict[str, Any]) -> None:
        """Interpolate inputs, then re-resolve the ``llm_overlay`` if the role changed.

        A role declared as a template (``"Researcher for {repo}"``) is not a
        key of an overlay written for the text a trace records until a kickoff
        fills the placeholders in, and that happens after ``post_init_setup``
        resolved ``llm``. So when interpolation rewrites the role inside an
        active overlay, the overlay is looked up again with the new text: a
        key sets ``llm`` to the mapped model, built with the declared llm's
        configuration (``create_llm_like``); a miss puts the declared ``llm``
        instance back, so a ``Crew`` reused for another input never keeps a
        previous role's model. Outside any block the rewrite changes nothing.
        A role the rewrite did not change is not looked up again —
        construction's resolution stands, and its ``llm`` instance is kept.

        The ``llm`` the agent ends up on inherits the streaming flag of the
        one it replaces: ``Crew.kickoff(stream=True)`` sets ``agent.llm.stream``
        before it interpolates. Two things resolved from ``llm`` before kickoff
        do NOT follow the swap — a task's string guardrail LLM (built with the
        Task) and the crew_creation telemetry span; a crew ``Memory`` built at
        kickoff does.

        The executor sees the new ``llm`` because it binds ``self.llm`` when a
        task runs, after kickoff has interpolated: ``execute_task`` ->
        ``_finalize_task_prompt`` -> ``prepare_tools`` ->
        ``create_agent_executor``, which assigns ``self.llm`` to the executor
        on every task (``_update_executor_parameters`` once it exists).
        """
        role_before = self.role
        super().interpolate_inputs(inputs)
        if self.role == role_before or overlay_active.get() is None:
            return
        previous = self.llm
        self.llm = self._resolved_overlay(self._declared_now())
        if isinstance(previous, BaseLLM) and isinstance(self.llm, BaseLLM):
            self.llm.stream = previous.stream

    def _resolved_overlay(self, declared: BaseLLM | None) -> BaseLLM | None:
        """The llm ``llm_overlay`` puts this agent on, given its ``declared`` one.

        The role's key wins over the model keys; with neither, ``declared``.
        What the overlay built is remembered, so a later miss can tell it from
        an llm the caller assigned.
        """
        resolved = overlay_llm_for(self.role, declared)
        if resolved is not declared:
            self._overlay_built = resolved
        return resolved

    def _declared_now(self) -> BaseLLM | None:
        """The llm this agent is declared with, as of now.

        Construction's ``create_llm(self.llm)`` unless the caller assigned
        another ``llm`` since: whatever is on ``llm`` that the overlay did not
        put there is the caller's, and a miss reverts to it. ``llm`` is a plain
        field, so what the caller assigned may be a model string or ``None``;
        it is resolved the way construction resolves it.
        """
        if self.llm is None or self.llm is not self._overlay_built:
            self._declared_llm = create_llm(self.llm)
        return self._declared_llm

    def _setup_agent_executor(self) -> None:
        """Initialize the agent's tools handler and optional tool cache.

        Tool-result caching is opt-in: a standalone agent gets a cache only
        when it was constructed with an explicit ``cache=True`` or a
        ``cache_handler``. Agents inside a crew additionally receive the
        crew's shared handler when ``Crew(cache=True)``. Without an opt-in,
        repeated tool calls with identical arguments always re-execute the
        tool — the safe default for live-data and state-mutating tools.
        """
        # Recorded before any crew can offer its shared handler at kickoff,
        # so copy() can distinguish a construction-time opt-in from runtime
        # crew wiring (which must not turn copies into cachers).
        self._constructor_cache_opt_in = bool(
            self.cache
            and (self.cache_handler is not None or "cache" in self.model_fields_set)
        )
        opted_in = self.cache_handler is not None or (
            "cache" in self.model_fields_set and self.cache
        )
        if opted_in:
            if not self.cache_handler:
                self.cache_handler = CacheHandler()
            self.set_cache_handler(self.cache_handler)

    def set_knowledge(self, crew_embedder: EmbedderConfig | None = None) -> None:
        """Initialize knowledge sources with the agent or crew embedder config."""
        try:
            if self.embedder is None and crew_embedder:
                self.embedder = crew_embedder

            if self.knowledge_sources:
                if isinstance(self.knowledge_sources, list) and all(
                    isinstance(k, BaseKnowledgeSource) for k in self.knowledge_sources
                ):
                    self.knowledge = Knowledge(
                        sources=self.knowledge_sources,
                        embedder=self.embedder,
                        collection_name=self.role,
                    )
                    self.knowledge.add_sources()
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid Knowledge Configuration: {e!s}") from e

    def set_skills(
        self,
        resolved_crew_skills: list[SkillModel] | None = None,
    ) -> None:
        """Load configured skills while preserving explicit disclosure levels.

        Path strings, Path objects, inline SKILL.md strings, and registry refs
        are loaded through the shared skill loader. Pre-loaded Skill objects
        keep their current disclosure level so callers can attach METADATA-only
        skills and progressively activate them later, except that an always-on
        skill with files is promoted to RESOURCES level so the agent can read
        them.

        Args:
            resolved_crew_skills: Pre-resolved crew skills. When provided,
                avoids redundant discovery per agent.
        """
        from crewai.crew import Crew

        if resolved_crew_skills is None:
            crew_skills = (
                self.crew.skills
                if isinstance(self.crew, Crew) and isinstance(self.crew.skills, list)
                else None
            )
        else:
            crew_skills = list(resolved_crew_skills)

        if not self.skills and not crew_skills:
            return

        items = list(self.skills) if self.skills else []
        if crew_skills:
            items.extend(crew_skills)

        self.skills = cast(
            list[Path | SkillModel | str] | None,
            [
                list_always_on_files(skill, source=self)
                for skill in load_skills(items, source=self, activate=False)
            ]
            or None,
        )

    def _add_skill_loader_tool(
        self,
        tools: list[BaseTool],
        task: Task | None = None,
    ) -> list[BaseTool]:
        """Add the internal loader used for request-scoped skill disclosure."""
        from crewai.skills.tool import LoadSkillTool, create_skill_loader_tool

        tools = [tool for tool in tools if not isinstance(tool, LoadSkillTool)]

        skill_models = [
            skill for skill in self.skills or [] if isinstance(skill, SkillModel)
        ]
        loader = create_skill_loader_tool(
            skill_models,
            source=self,
            task=task,
            reserved_names=[tool.name for tool in tools],
        )
        if loader is None:
            return tools
        return [*tools, loader]

    def _is_any_available_memory(self) -> bool:
        """Check if unified memory is available (agent or crew)."""
        if getattr(self, "memory", None):
            return True
        if self.crew and getattr(self.crew, "_memory", None):
            return True
        return False

    def _supports_native_tool_calling(self, tools: list[BaseTool]) -> bool:
        """Check if the LLM supports native function calling with the given tools.

        Args:
            tools: List of tools to check against.

        Returns:
            True if native function calling is supported and tools are available.
        """
        return (
            hasattr(self.llm, "supports_function_calling")
            and callable(getattr(self.llm, "supports_function_calling", None))
            and self.llm.supports_function_calling()  # type: ignore[union-attr]
            and len(tools) > 0
        )

    def _prepare_task_execution(
        self,
        task: Task,
        context: str | None,
    ) -> str:
        """Prepare common setup for task execution shared by sync and async paths.

        Handles reasoning, prompt building, and memory retrieval.

        Args:
            task: Task to execute.
            context: Context to execute the task in.

        Returns:
            The task prompt after memory retrieval, ready for knowledge lookup.
        """
        get_env_context()

        self.reset_tool_failures()
        self.tools_results = []

        if self.tools_handler:
            self.tools_handler.last_used_tool = None

        task_prompt = task.prompt()
        task_prompt = build_task_prompt_with_schema(task, task_prompt)
        task_prompt = format_task_with_context(task_prompt, context)
        return self._retrieve_memory_context(task, task_prompt)

    def _with_spreadsheets(
        self,
        task_prompt: str,
        tools: list[BaseTool] | None,
        spreadsheets: SpreadsheetInputs,
    ) -> tuple[str, list[BaseTool] | None]:
        """The task prompt and tools, plus the overview and tools for the
        spreadsheets the task's URLs point to; unchanged when there are none."""
        if not spreadsheets.overview:
            return task_prompt, tools
        configured = tools or list(self.tools or [])
        return (
            f"{task_prompt}\n\n{spreadsheets.overview}",
            with_spreadsheet_tools(configured, spreadsheets),
        )

    def _finalize_task_prompt(
        self,
        task_prompt: str,
        tools: list[BaseTool] | None,
        task: Task,
    ) -> str:
        """Apply skill context, tool preparation, and training data to the task prompt.

        Args:
            task_prompt: The task prompt after memory and knowledge retrieval.
            tools: Tools to use for the task.
            task: Task to execute.

        Returns:
            The fully prepared task prompt.
        """
        prepare_tools(self, tools, task)
        self._emit_skill_usage(task)

        return apply_training_data(self, task_prompt)

    def _emit_skill_usage(self, task: Task) -> None:
        """Emit usage for always-on skills injected into this task's prompt.

        Metadata-only skills emit from ``LoadSkillTool`` if the model selects
        them. This method covers explicitly activated and inline skills, whose
        instructions are rendered on every execution.

        Args:
            task: The task whose prompt the skills are being applied to.
        """
        if not self.skills:
            return

        for skill in self.skills:
            if (
                not isinstance(skill, SkillModel)
                or skill.disclosure_level < INSTRUCTIONS
            ):
                continue
            crewai_event_bus.emit(
                self,
                event=SkillUsedEvent(
                    from_agent=self,
                    from_task=task,
                    skill_name=skill.name,
                    skill_path=skill.path,
                    disclosure_level=skill.disclosure_level,
                ),
            )

    def _retrieve_memory_context(self, task: Task, task_prompt: str) -> str:
        """Retrieve memory context and append it to the task prompt.

        Args:
            task: The task being executed.
            task_prompt: The current task prompt.

        Returns:
            The task prompt, potentially augmented with memory context.
        """
        if not self._is_any_available_memory():
            return task_prompt

        crewai_event_bus.emit(
            self,
            event=MemoryRetrievalStartedEvent(
                task_id=str(task.id) if task else None,
                source_type="agent",
                from_agent=self,
                from_task=task,
            ),
        )

        start_time = time.time()
        memory = ""

        try:
            unified_memory = getattr(self, "memory", None) or (
                getattr(self.crew, "_memory", None) if self.crew else None
            )
            if unified_memory is not None:
                query = task.description
                matches = unified_memory.recall(query, limit=5)
                if matches:
                    memory = "Relevant memories:\n" + "\n".join(
                        m.format() for m in matches
                    )
            if memory.strip() != "":
                task_prompt += I18N_DEFAULT.slice("memory").format(memory=memory)

            crewai_event_bus.emit(
                self,
                event=MemoryRetrievalCompletedEvent(
                    task_id=str(task.id) if task else None,
                    memory_content=memory,
                    retrieval_time_ms=(time.time() - start_time) * 1000,
                    source_type="agent",
                    from_agent=self,
                    from_task=task,
                ),
            )
        except Exception as e:
            crewai_event_bus.emit(
                self,
                event=MemoryRetrievalFailedEvent(
                    task_id=str(task.id) if task else None,
                    source_type="agent",
                    from_agent=self,
                    from_task=task,
                    error=str(e),
                ),
            )
            # a deny aborts the task; any other failure degrades to no memory
            if isinstance(e, HookAborted):
                raise

        return task_prompt

    def _finalize_task_execution(self, task: Task, result: Any) -> Any:
        """Finalize task execution with RPM cleanup, tool processing, and event emission.

        Args:
            task: The task that was executed.
            result: The raw execution result.

        Returns:
            The processed result.
        """
        if self.max_rpm and self._rpm_controller:
            self._rpm_controller.stop_rpm_counter()

        result = process_tool_results(self, result)

        output_for_event = result
        if (
            AgentResponseProtocol is not None
            and isinstance(result, BaseModel)
            and isinstance(result, AgentResponseProtocol)
        ):
            output_for_event = str(result.message)
        elif not isinstance(result, str):
            output_for_event = str(result)

        crewai_event_bus.emit(
            self,
            event=AgentExecutionCompletedEvent(
                agent=self, task=task, output=output_for_event
            ),
        )

        save_last_messages(self)
        record_run_messages(task, self._last_messages)
        self._cleanup_mcp_clients()

        return result

    def _check_execution_error(self, e: Exception, task: Task) -> None:
        """Check if an execution error should be re-raised immediately.

        Args:
            e: The exception that occurred.
            task: The task being executed.

        Raises:
            Exception: If the error is from litellm, a passthrough, or retries are exhausted.
        """
        if isinstance(e, _passthrough_exceptions):
            raise
        # A retry re-enters execute_task, which opens a new agent_execution_started
        # scope, so every failed attempt has to close its own.
        crewai_event_bus.emit(
            self,
            event=AgentExecutionErrorEvent(
                agent=self,
                task=task,
                error=str(e),
            ),
        )
        if e.__class__.__module__.startswith("litellm"):
            raise e
        self._times_executed += 1
        if self._times_executed > self.max_retry_limit:
            raise e

    def _handle_execution_error(
        self,
        e: Exception,
        task: Task,
        context: str | None,
        tools: list[BaseTool] | None,
    ) -> Any:
        """Handle execution errors with retry logic (sync path).

        Args:
            e: The exception that occurred.
            task: The task being executed.
            context: Task context.
            tools: Task tools.

        Returns:
            Result from retried execution.
        """
        self._check_execution_error(e, task)
        self._current_run = None  # The retry takes the agent for itself.
        return self.execute_task(task, context, tools)

    async def _handle_execution_error_async(
        self,
        e: Exception,
        task: Task,
        context: str | None,
        tools: list[BaseTool] | None,
    ) -> Any:
        """Handle execution errors with retry logic (async path).

        Args:
            e: The exception that occurred.
            task: The task being executed.
            context: Task context.
            tools: Task tools.

        Returns:
            Result from retried execution.
        """
        self._check_execution_error(e, task)
        self._current_run = None  # The retry takes the agent for itself.
        return await self.aexecute_task(task, context, tools)

    def message(self, content: str, **kwargs: Any) -> str:
        """Send a single message and get a response.

        Creates a temporary Task + Crew, executes, and returns the raw output.
        """
        from crewai.crew import Crew
        from crewai.task import Task
        from crewai.types.streaming import CrewStreamingOutput

        task = Task(
            description=content,
            expected_output="Respond to the user's message appropriately.",
            agent=self,
        )
        crew = Crew(
            agents=[self],
            tasks=[task],
            verbose=self.verbose,
            memory=self.memory or False,
        )
        result = crew.kickoff()
        if isinstance(result, CrewStreamingOutput):
            return result.result.raw
        return result.raw

    def execute_task(
        self,
        task: Task,
        context: str | None = None,
        tools: list[BaseTool] | None = None,
    ) -> Any:
        """Execute a task with the agent.

        Args:
            task: Task to execute.
            context: Context to execute the task in.
            tools: Tools to use for the task.

        Returns:
            Output of the agent

        Raises:
            TimeoutError: If execution exceeds the maximum execution time.
            ValueError: If the max execution time is not a positive integer.
            RuntimeError: If the agent execution fails for other reasons.
        """
        run = routed(self, _task_request(task, context), task._routed_to)
        this_run = self._start_run() if run is self else None
        if run is self and this_run is None:
            run = copy_for_run(self)
        if run is not self:
            task._routed_to = run._routed_to
            try:
                with streaming_like(self, run):
                    return Agent.execute_task(run, task, context, tools)
            finally:
                self._last_messages = run._last_messages
                self._tool_failures = run._tool_failures

        try:
            spreadsheets = read_spreadsheet_inputs(task_input_text(task))
            scope = enter_spreadsheet_scope(spreadsheets)
            try:
                return self._execute_task(task, context, tools, spreadsheets)
            finally:
                exit_spreadsheet_scope(scope)
        finally:
            self._end_run(this_run)

    def _start_run(self) -> object | None:
        """Take this agent for one run of a task; None when it is already taken."""
        with _start_run_lock:
            if self._current_run is not None:
                return None
            self._current_run = object()
            return self._current_run

    def _end_run(self, run: object | None) -> None:
        """Free this agent, unless ``run`` has already given it up."""
        with _start_run_lock:
            if self._current_run is run:
                self._current_run = None

    def _execute_task(
        self,
        task: Task,
        context: str | None,
        tools: list[BaseTool] | None,
        spreadsheets: SpreadsheetInputs,
    ) -> Any:
        task_prompt = self._prepare_task_execution(task, context)

        knowledge_config = get_knowledge_config(self)
        task_prompt = handle_knowledge_retrieval(
            self,
            task,
            task_prompt,
            knowledge_config,
            self.knowledge.query if self.knowledge else lambda *a, **k: None,
            self.crew.query_knowledge
            if self.crew and not isinstance(self.crew, str)
            else lambda *a, **k: None,
        )

        task_prompt, tools = self._with_spreadsheets(task_prompt, tools, spreadsheets)
        task_prompt = self._finalize_task_prompt(task_prompt, tools, task)

        try:
            crewai_event_bus.emit(
                self,
                event=AgentExecutionStartedEvent(
                    agent=self,
                    tools=self.tools,
                    task_prompt=task_prompt,
                    task=task,
                ),
            )

            validate_max_execution_time(self.max_execution_time)
            if self.max_execution_time is not None:
                result = self._execute_with_timeout(
                    task_prompt, task, self.max_execution_time
                )
            else:
                result = self._execute_without_timeout(task_prompt, task)

        except TimeoutError as e:
            crewai_event_bus.emit(
                self,
                event=AgentExecutionErrorEvent(
                    agent=self,
                    task=task,
                    error=str(e),
                ),
            )
            raise e
        except Exception as e:
            # The retry runs a whole execute_task of its own, result already finalized.
            return self._handle_execution_error(e, task, context, tools)

        return self._finalize_task_execution(task, result)

    def _task_deadline_expired(self) -> bool:
        """Whether the agent executor's task deadline has passed.

        The executor raises its own TimeoutError when this deadline passes. A
        TimeoutError raised while the task still has time left came from user
        code, such as a tool or an LLM client timing out on its own.
        """
        executor = self.agent_executor
        if not isinstance(executor, AgentExecutor):
            return False
        time_left = executor.time_left()
        return time_left is not None and time_left <= 0

    def _execute_with_timeout(self, task_prompt: str, task: Task, timeout: int) -> Any:
        """Execute a task with a timeout.

        Args:
            task_prompt: The prompt to send to the agent.
            task: The task being executed.
            timeout: Maximum execution time in seconds.

        Returns:
            The output of the agent.

        Raises:
            TimeoutError: If execution exceeds the timeout.
            RuntimeError: If execution fails for other reasons.
        """
        with run_scope((TimeoutError,)):
            ctx = contextvars.copy_context()
            executor = concurrent.futures.ThreadPoolExecutor()
            try:
                future = executor.submit(
                    ctx.run,
                    self._execute_without_timeout,
                    task_prompt=task_prompt,
                    task=task,
                )

                done, _ = concurrent.futures.wait([future], timeout=timeout)
                if not done:
                    if not future.cancel():
                        # The worker runs on, so the agent stays taken until it is done.
                        self._current_run = future
                        future.add_done_callback(self._end_run)
                    raise TimeoutError(
                        f"Task '{task.description}' execution timed out after {timeout} seconds. Consider increasing max_execution_time or optimizing the task."
                    )
                try:
                    return future.result()
                except _passthrough_exceptions:
                    # Wrapping a deliberate stop in RuntimeError would hide it from
                    # _check_execution_error and trigger the retry loop instead.
                    future.cancel()
                    raise
                except TimeoutError as e:
                    if not self._task_deadline_expired():
                        # Raised inside the task by user code (a tool or an LLM client
                        # timing out on its own) before the task's deadline: keep the
                        # original error and let the normal retry handling see it.
                        future.cancel()
                        raise RuntimeError(f"Task execution failed: {e!s}") from e
                    raise TimeoutError(
                        f"Task '{task.description}' execution timed out after {timeout} seconds. Consider increasing max_execution_time or optimizing the task."
                    ) from e
                except Exception as e:
                    future.cancel()
                    raise RuntimeError(f"Task execution failed: {e!s}") from e
            finally:
                # A context manager would call shutdown(wait=True), which blocks
                # until a timed-out worker returns and makes max_execution_time
                # report the timeout only after the work has already finished.
                executor.shutdown(wait=False, cancel_futures=True)

    def _execute_without_timeout(self, task_prompt: str, task: Task) -> Any:
        """Execute a task without a timeout.

        Args:
            task_prompt: The prompt to send to the agent.
            task: The task being executed.

        Returns:
            The output of the agent.
        """
        if not self.agent_executor:
            raise RuntimeError("Agent executor is not initialized.")

        invoke_result = self.agent_executor.invoke(
            {
                "input": task_prompt,
                "tool_names": self.agent_executor.tools_names,
                "tools": self.agent_executor.tools_description,
                "ask_for_human_input": task.human_input,
            }
        )
        if inspect.isawaitable(invoke_result):
            invoke_result.close()
            raise RuntimeError(
                "Agent execution was invoked synchronously from within a running "
                "event loop. Use `agent.kickoff_async()` / `crew.kickoff_async()` "
                "(or `await agent.aexecute_task(...)`) when calling from async code."
            )
        return invoke_result["output"]

    async def aexecute_task(
        self,
        task: Task,
        context: str | None = None,
        tools: list[BaseTool] | None = None,
    ) -> Any:
        """Execute a task with the agent asynchronously.

        Args:
            task: Task to execute.
            context: Context to execute the task in.
            tools: Tools to use for the task.

        Returns:
            Output of the agent.

        Raises:
            TimeoutError: If execution exceeds the maximum execution time.
            ValueError: If the max execution time is not a positive integer.
            RuntimeError: If the agent execution fails for other reasons.
        """
        run = await asyncio.to_thread(
            routed, self, _task_request(task, context), task._routed_to
        )
        this_run = self._start_run() if run is self else None
        if run is self and this_run is None:
            run = copy_for_run(self)
        if run is not self:
            task._routed_to = run._routed_to
            try:
                with streaming_like(self, run):
                    return await Agent.aexecute_task(run, task, context, tools)
            finally:
                self._last_messages = run._last_messages
                self._tool_failures = run._tool_failures

        try:
            # Downloading and parsing block, so they stay off the event loop.
            spreadsheets = await asyncio.to_thread(
                read_spreadsheet_inputs, task_input_text(task)
            )
            scope = enter_spreadsheet_scope(spreadsheets)
            try:
                return await self._aexecute_task(task, context, tools, spreadsheets)
            finally:
                exit_spreadsheet_scope(scope)
        finally:
            self._end_run(this_run)

    async def _aexecute_task(
        self,
        task: Task,
        context: str | None,
        tools: list[BaseTool] | None,
        spreadsheets: SpreadsheetInputs,
    ) -> Any:
        task_prompt = self._prepare_task_execution(task, context)

        knowledge_config = get_knowledge_config(self)
        task_prompt = await ahandle_knowledge_retrieval(
            self, task, task_prompt, knowledge_config
        )

        task_prompt, tools = self._with_spreadsheets(task_prompt, tools, spreadsheets)
        task_prompt = self._finalize_task_prompt(task_prompt, tools, task)

        try:
            crewai_event_bus.emit(
                self,
                event=AgentExecutionStartedEvent(
                    agent=self,
                    tools=self.tools,
                    task_prompt=task_prompt,
                    task=task,
                ),
            )

            validate_max_execution_time(self.max_execution_time)
            if self.max_execution_time is not None:
                result = await self._aexecute_with_timeout(
                    task_prompt, task, self.max_execution_time
                )
            else:
                result = await self._aexecute_without_timeout(task_prompt, task)

        except TimeoutError as e:
            crewai_event_bus.emit(
                self,
                event=AgentExecutionErrorEvent(
                    agent=self,
                    task=task,
                    error=str(e),
                ),
            )
            raise e
        except Exception as e:
            # The retry runs a whole aexecute_task of its own, result already finalized.
            return await self._handle_execution_error_async(e, task, context, tools)

        return self._finalize_task_execution(task, result)

    async def _aexecute_with_timeout(
        self, task_prompt: str, task: Task, timeout: int
    ) -> Any:
        """Execute a task with a timeout asynchronously.

        Args:
            task_prompt: The prompt to send to the agent.
            task: The task being executed.
            timeout: Maximum execution time in seconds.

        Returns:
            The output of the agent.

        Raises:
            TimeoutError: If execution exceeds the timeout.
            RuntimeError: If execution fails for other reasons.
        """
        started_at = time.monotonic()
        with run_scope((TimeoutError, asyncio.CancelledError)):
            try:
                return await asyncio.wait_for(
                    self._aexecute_without_timeout(task_prompt, task),
                    timeout=timeout,
                )
            except RunAbandonedError:
                raise
            except (asyncio.TimeoutError, TimeoutError) as e:
                if (
                    not self._task_deadline_expired()
                    and time.monotonic() - started_at < timeout
                ):
                    # Raised inside the task by user code (a tool or an LLM client
                    # timing out on its own) before the task's deadline: keep the
                    # original error and let the normal retry handling see it.
                    raise RuntimeError(f"Task execution failed: {e!s}") from e
                raise TimeoutError(
                    f"Task '{task.description}' execution timed out after {timeout} seconds. "
                    "Consider increasing max_execution_time or optimizing the task."
                ) from e

    async def _aexecute_without_timeout(self, task_prompt: str, task: Task) -> Any:
        """Execute a task without a timeout asynchronously.

        Args:
            task_prompt: The prompt to send to the agent.
            task: The task being executed.

        Returns:
            The output of the agent.
        """
        if not self.agent_executor:
            raise RuntimeError("Agent executor is not initialized.")

        result = await self.agent_executor.ainvoke(
            {
                "input": task_prompt,
                "tool_names": self.agent_executor.tools_names,
                "tools": self.agent_executor.tools_description,
                "ask_for_human_input": task.human_input,
            }
        )
        return result["output"]

    def _build_execution_prompt(
        self, raw_tools: list[BaseTool]
    ) -> tuple[
        SystemPromptResult | StandardPromptResult, list[str], Callable[[], bool] | None
    ]:
        """Build the execution prompt, stop words, and RPM limit function.

        Args:
            raw_tools: The raw tools available to the agent.

        Returns:
            A tuple of (prompt, stop_words, rpm_limit_fn).
        """
        from crewai.skills.tool import LoadSkillTool

        use_native_tool_calling = self._supports_native_tool_calling(raw_tools)

        prompt = Prompts(
            agent=self,
            has_tools=len(raw_tools) > 0,
            use_native_tool_calling=use_native_tool_calling,
            use_system_prompt=self.use_system_prompt,
            system_template=self.system_template,
            prompt_template=self.prompt_template,
            response_template=self.response_template,
            skill_loader_tool_name=next(
                (tool.name for tool in raw_tools if isinstance(tool, LoadSkillTool)),
                None,
            ),
        ).task_execution()

        stop_words = [I18N_DEFAULT.slice("observation")]
        if self.response_template:
            stop_words.append(
                self.response_template.split("{{ .Response }}")[1].strip()
            )

        rpm_limit_fn = (
            self._rpm_controller.check_or_wait if self._rpm_controller else None
        )

        return prompt, stop_words, rpm_limit_fn

    def _with_artifact_tool(
        self, tools: list[BaseTool], task: Task | None = None
    ) -> list[BaseTool]:
        """Add the save_artifact tool when ``artifacts`` is on and none is there.

        A crew adds it already; this covers a task run outside a crew and kickoff.
        """
        if not self.artifacts or "save_artifact" in {
            sanitize_tool_name(t.name) for t in tools
        }:
            return tools
        from crewai.artifacts import SaveArtifactTool

        return [*tools, SaveArtifactTool(agent=self, task=task)]

    def create_agent_executor(
        self, tools: list[BaseTool] | None = None, task: Task | None = None
    ) -> None:
        """Create the AgentExecutor for the agent."""
        configured_tools = tools if tools is not None else self.tools or []
        raw_tools = self._with_artifact_tool(list(configured_tools), task=task)
        raw_tools = _with_approval_stand_ins(
            self, self._add_skill_loader_tool(raw_tools, task=task)
        )
        parsed_tools = parse_tools(raw_tools)

        prompt, stop_words, rpm_limit_fn = self._build_execution_prompt(raw_tools)

        if self.agent_executor is not None:
            self._update_executor_parameters(
                task=task,
                tools=parsed_tools,
                raw_tools=raw_tools,
                prompt=prompt,
                stop_words=stop_words,
                rpm_limit_fn=rpm_limit_fn,
            )
        else:
            if not isinstance(self.llm, BaseLLM):
                raise RuntimeError(
                    "LLM must be resolved before creating agent executor."
                )
            self.agent_executor = self.executor_class(
                llm=self.llm,
                task=task,
                agent=self,
                crew=self.crew,
                tools=parsed_tools,
                prompt=prompt,
                original_tools=raw_tools,
                stop_words=stop_words,
                max_iter=self.max_iter,
                tools_handler=self.tools_handler,
                tools_names=get_tool_names(parsed_tools),
                tools_description=render_text_description_and_args(parsed_tools),
                step_callback=self.step_callback,
                function_calling_llm=self.function_calling_llm,
                respect_context_window=self.respect_context_window,
                request_within_rpm_limit=rpm_limit_fn,
                callbacks=[TokenCalcHandler(self._token_process)],
                response_model=(
                    task.response_model or task.output_pydantic or task.output_json
                )
                if task
                else None,
            )
            if isinstance(self.agent_executor, AgentExecutor):
                self.agent_executor.use_better_compaction = self.use_better_compaction
                if task is not None and self.max_execution_time is not None:
                    self.agent_executor.stop_after(self.max_execution_time)

    def _update_executor_parameters(
        self,
        task: Task | None,
        tools: list[CrewStructuredTool],
        raw_tools: list[BaseTool],
        prompt: SystemPromptResult | StandardPromptResult,
        stop_words: list[str],
        rpm_limit_fn: Callable | None,  # type: ignore[type-arg]
    ) -> None:
        """Update executor parameters without recreating instance.

        Args:
            task: Task to execute.
            tools: Parsed tools.
            raw_tools: Original tools.
            prompt: Generated prompt.
            stop_words: Stop words list.
            rpm_limit_fn: RPM limit callback function.
        """
        if self.agent_executor is None:
            raise RuntimeError("Agent executor is not initialized.")
        if not isinstance(self.llm, BaseLLM):
            raise RuntimeError(
                "LLM must be resolved before updating agent executor parameters."
            )

        if task is not None:
            self.agent_executor.task = task
        self.agent_executor.llm = self.llm
        self.agent_executor.tools = tools
        self.agent_executor.original_tools = raw_tools
        self.agent_executor.prompt = prompt
        self.agent_executor.stop_words = stop_words
        self.agent_executor.tools_names = get_tool_names(tools)
        self.agent_executor.tools_description = render_text_description_and_args(tools)
        self.agent_executor.response_model = (
            (task.response_model or task.output_pydantic or task.output_json)
            if task
            else None
        )

        self.agent_executor.tools_handler = self.tools_handler
        self.agent_executor.request_within_rpm_limit = rpm_limit_fn
        if isinstance(self.agent_executor, AgentExecutor):
            self.agent_executor.use_better_compaction = self.use_better_compaction
            # A task is timed around execute_task: a limit left by a resumed
            # kickoff on this executor must not stop it. Give the executor the
            # task's own limit so a timed-out task stops before its next model
            # request or tool call.
            self.agent_executor.stop_after(None)
            if task is not None and self.max_execution_time is not None:
                self.agent_executor.stop_after(self.max_execution_time)

    def get_delegation_tools(self, agents: Sequence[BaseAgent]) -> list[BaseTool]:
        agent_tools = AgentTools(agents=agents)
        return agent_tools.tools()

    def get_platform_tools(self, apps: list[PlatformAppOrAction]) -> list[BaseTool]:
        """Resolve platform app selectors into tools.

        Args:
            apps: App or ``app/action`` selectors to resolve.

        Returns:
            The resolved tools, or an empty list when none resolve or resolution
            fails for another reason, such as a missing token. A non-empty
            ``apps`` that resolves to no tools emits an
            ``UnresolvedPlatformAppsWarning`` naming the agent and its apps.

        Raises:
            PlatformAppsUnavailableError: CrewAI AMP named apps it cannot
                resolve, because they are not connected or it does not know
                them. Running without them would let the agent invent what
                they would have returned.
        """
        platform_tools: list[BaseTool] = []
        cause = ""
        try:
            from crewai_tools import (
                CrewaiPlatformTools,
            )

            platform_tools = CrewaiPlatformTools(apps=apps)
        except PlatformAppsUnavailableError:
            raise
        except Exception as e:
            self._logger.log("error", f"Error getting platform tools: {e!s}")
            cause = f" Cause: {e!s}"

        if apps and not platform_tools:
            # Logger.log above is verbose-gated; without a warning a bad `apps`
            # entry only shows up later as a task the agent couldn't do.
            warnings.warn(
                UnresolvedPlatformAppsWarning(
                    # A role YAML folds (`role: >`) ends in a newline.
                    self.role.strip(),
                    [str(app) for app in apps],
                    [],
                    cause,
                ),
                stacklevel=2,
            )

        return platform_tools

    def get_mcp_tools(self, mcps: list[str | MCPServerConfig]) -> list[BaseTool]:
        """Convert MCP server references/configs to CrewAI tools.

        Delegates to :class:`~crewai.mcp.tool_resolver.MCPToolResolver`.
        """
        self._cleanup_mcp_clients()
        from crewai.mcp.tool_resolver import MCPToolResolver

        self._mcp_resolver = MCPToolResolver(agent=self, logger=self._logger)
        return self._mcp_resolver.resolve(mcps)

    def _cleanup_mcp_clients(self) -> None:
        """Cleanup MCP client connections after task execution."""
        if self._mcp_resolver is not None:
            self._mcp_resolver.cleanup()
            self._mcp_resolver = None

    @staticmethod
    def get_multimodal_tools() -> Sequence[BaseTool]:
        """Return tools for multimodal agent capabilities."""
        from crewai.tools.agent_tools.add_image_tool import AddImageTool

        return [AddImageTool()]

    def get_code_execution_tools(self) -> list[Any]:
        """Deprecated: CodeInterpreterTool is no longer available."""
        warnings.warn(
            "CodeInterpreterTool is no longer available. "
            "Use dedicated sandbox services like E2B or Modal.",
            DeprecationWarning,
            stacklevel=2,
        )
        return []

    @staticmethod
    def get_output_converter(
        llm: BaseLLM, text: str, model: type[BaseModel], instructions: str
    ) -> Converter:
        """Create a Converter instance for transforming LLM output to a structured model."""
        return Converter(llm=llm, text=text, model=model, instructions=instructions)

    def _training_handler(self, task_prompt: str) -> str:
        """Handle training data for the agent task prompt to improve output on Training."""
        if data := CrewTrainingHandler(TRAINING_DATA_FILE).load():
            agent_id = str(self.id)

            if data.get(agent_id):
                human_feedbacks = [
                    i["human_feedback"] for i in data.get(agent_id, {}).values()
                ]
                task_prompt += (
                    "\n\nYou MUST follow these instructions: \n "
                    + "\n - ".join(human_feedbacks)
                )

        return task_prompt

    def _use_trained_data(self, task_prompt: str) -> str:
        """Use trained data for the agent task prompt to improve output."""
        crew_trained_agents_file = (
            getattr(self.crew, "trained_agents_file", None)
            if self.crew and not isinstance(self.crew, str)
            else None
        )
        trained_file = (
            os.fspath(crew_trained_agents_file)
            if crew_trained_agents_file
            else os.getenv(CREWAI_TRAINED_AGENTS_FILE_ENV, TRAINED_AGENTS_DATA_FILE)
        )

        legacy_file = os.path.splitext(trained_file)[0] + ".pkl"
        if (
            not os.path.exists(trained_file)
            and trained_file == TRAINED_AGENTS_DATA_FILE
            and os.path.exists(legacy_file)
        ):
            warnings.warn(
                f"Ignoring {legacy_file}: "
                + PICKLE_UNSUPPORTED_MESSAGE.format(file_name=legacy_file),
                UserWarning,
                stacklevel=2,
            )

        if data := CrewTrainingHandler(trained_file).load():
            if trained_data_output := data.get(self.role):
                suggestions = (
                    trained_data_output.get("suggestions")
                    if isinstance(trained_data_output, dict)
                    else None
                )
                if not isinstance(suggestions, list) or not all(
                    isinstance(item, str) for item in suggestions
                ):
                    raise ValueError(
                        f"Trained data for agent '{self.role}' in {trained_file} "
                        "must contain a list of string suggestions."
                    )
                task_prompt += (
                    "\n\nYou MUST follow these instructions: \n - "
                    + "\n - ".join(suggestions)
                )
        return task_prompt

    @staticmethod
    def _render_text_description(tools: list[Any]) -> str:
        """Render the tool name and description in plain text.

        Output will be in the format of:

        .. code-block:: markdown

            search: This tool is used for search
            calculator: This tool is used for math
        """
        return "\n".join(
            [
                f"Tool name: {sanitize_tool_name(tool.name)}\nTool description:\n{tool.description}"
                for tool in tools
            ]
        )

    def _validate_docker_installation(self) -> None:
        """Deprecated: No-op. CodeInterpreterTool is no longer available."""
        warnings.warn(
            "CodeInterpreterTool is no longer available. "
            "Use dedicated sandbox services like E2B or Modal.",
            DeprecationWarning,
            stacklevel=2,
        )
        return

    def __repr__(self) -> str:
        return f"Agent(role={self.role}, goal={self.goal}, backstory={self.backstory})"

    @property
    def fingerprint(self) -> Fingerprint:
        """
        Get the agent's fingerprint.

        Returns:
            Fingerprint: The agent's fingerprint
        """
        return self.security_config.fingerprint

    def set_fingerprint(self, fingerprint: Fingerprint) -> None:
        """Set the agent's security fingerprint."""
        self.security_config.fingerprint = fingerprint

    @property
    def last_messages(self) -> list[LLMMessage]:
        """Get messages from the last task execution.

        Returns:
            List of LLM messages from the most recent task execution.
        """
        return self._last_messages

    def _get_knowledge_search_query(self, task_prompt: str, task: Task) -> str | None:
        """Generate a search query for the knowledge base based on the task description."""
        crewai_event_bus.emit(
            self,
            event=KnowledgeQueryStartedEvent(
                task_prompt=task_prompt,
                from_task=task,
                from_agent=self,
            ),
        )
        query = I18N_DEFAULT.slice("knowledge_search_query").format(
            task_prompt=task_prompt
        )
        rewriter_prompt = I18N_DEFAULT.slice("knowledge_search_query_system_prompt")
        if not isinstance(self.llm, BaseLLM):
            self._logger.log(
                "warning",
                f"Knowledge search query failed: LLM for agent '{self.role}' is not an instance of BaseLLM",
            )
            crewai_event_bus.emit(
                self,
                event=KnowledgeQueryFailedEvent(
                    error="LLM is not compatible with knowledge search queries",
                    from_task=task,
                    from_agent=self,
                ),
            )
            return None

        try:
            messages: list[LLMMessage] = [
                {"role": "system", "content": rewriter_prompt},
                {"role": "user", "content": query},
            ]
            rewritten_query = self.llm.call(messages)
            crewai_event_bus.emit(
                self,
                event=KnowledgeQueryCompletedEvent(
                    query=query,
                    from_task=task,
                    from_agent=self,
                ),
            )
            return rewritten_query
        except HookAborted as e:
            # A deny still owes the started event above its terminal event; only
            # the fallback to no query is skipped.
            crewai_event_bus.emit(
                self,
                event=KnowledgeQueryFailedEvent(
                    error=str(e),
                    from_task=task,
                    from_agent=self,
                ),
            )
            raise
        except Exception as e:
            crewai_event_bus.emit(
                self,
                event=KnowledgeQueryFailedEvent(
                    error=str(e),
                    from_task=task,
                    from_agent=self,
                ),
            )
            return None

    def _prepare_kickoff(
        self,
        messages: str | list[LLMMessage],
        response_format: type[Any] | None = None,
        input_files: dict[str, FileInput] | None = None,
        spreadsheets: SpreadsheetInputs | None = None,
    ) -> tuple[AgentExecutor, dict[str, Any], dict[str, Any], list[CrewStructuredTool]]:
        """Prepare common setup for kickoff execution.

        This method handles all the common preparation logic shared between
        kickoff() and kickoff_async(), including tool processing, prompt building,
        executor creation, and input formatting.

        Args:
            messages: Either a string query or a list of message dictionaries.
            response_format: Optional Pydantic model for structured output.
            input_files: Optional dict of named files to attach to the message.
            spreadsheets: The spreadsheets the input's URLs point to, already
                read; read here when not given.

        Returns:
            Tuple of (executor, inputs, agent_info, parsed_tools) ready for execution.
        """
        if spreadsheets is None:
            spreadsheets = read_spreadsheet_inputs(kickoff_input_text(messages))
        self.reset_tool_failures()

        all_files: dict[str, Any] = {}
        history: list[LLMMessage] = []
        trailing: list[LLMMessage] = []
        if isinstance(messages, str):
            formatted_messages = messages
            recall_text = messages
        else:
            # A message with no text still carries meaning when it holds tool
            # calls or is a tool result; dropping those leaves a `tool` message
            # with no preceding `assistant` tool_calls, which providers reject.
            carried = [msg for msg in messages if _carries_payload(msg)]
            # The executor's prompt needs one request string, so exactly one
            # message is promoted to it and the rest keep their roles as
            # history. Joining them all into one string told the model the
            # assistant's own replies were the user's.
            request_index = _request_index(carried)
            request = carried[request_index] if carried else None
            formatted_messages = message_content_text(request) if request else ""
            # Split, rather than one history list: the promoted request keeps
            # its position in the conversation. Sending everything before it
            # would hoist a trailing tool pair above the question it answers,
            # which is the wrong chronology even where a provider tolerates it.
            if request is not None:
                history = carried[:request_index]
                trailing = carried[request_index + 1 :]
            recall_text = "\n".join(
                message_content_text(msg) for msg in carried if msg.get("content")
            )
            # Only the request's attachments go on the current turn; a history
            # message keeps its own, so unioning them all would send prior
            # attachments twice.
            if request is not None and request.get("files"):
                all_files.update(request["files"])

        if input_files:
            all_files.update(input_files)

        if self.tools_handler:
            self.tools_handler.last_used_tool = None

        if self.apps:
            platform_tools = self.get_platform_tools(self.apps)
            if platform_tools:
                if self.tools is None:
                    self.tools = []
                self.tools.extend(platform_tools)
        # Listed per kickoff and kept off self.tools: a signed list belongs to its caller.
        mcp_tools = self.get_mcp_tools(self.mcps) if self.mcps else []

        raw_tools = with_spreadsheet_tools(
            [*(self.tools or []), *mcp_tools], spreadsheets
        )

        agent_memory = getattr(self, "memory", None)
        if agent_memory is not None:
            from crewai.tools.memory_tools import create_memory_tools

            existing_names = {sanitize_tool_name(t.name) for t in raw_tools}
            raw_tools.extend(
                mt
                for mt in create_memory_tools(agent_memory)
                if sanitize_tool_name(mt.name) not in existing_names
            )

        # A crew builds knowledge and injects it into the task prompt; a
        # standalone agent builds it on first use and searches it on demand.
        if self.knowledge_sources and self.knowledge is None:
            self.set_knowledge()
        if self.knowledge is not None:
            from crewai.tools.knowledge_tools import create_knowledge_tool

            knowledge_tool = create_knowledge_tool(
                self.knowledge, get_knowledge_config(self)
            )
            # As with memory, a tool of the agent's own keeps the name.
            if sanitize_tool_name(knowledge_tool.name) not in {
                sanitize_tool_name(t.name) for t in raw_tools
            }:
                raw_tools.append(knowledge_tool)

        raw_tools = self._with_artifact_tool(raw_tools)
        # The model is sent only the file types its provider takes; the rest
        # would be dropped, so the agent reads those with read_file, as in a crew.
        native_files, files_needing_tool = split_files_for_llm(self.llm, all_files)
        read_file_name = READ_FILE
        if files_needing_tool:
            raw_tools, read_file_name = with_read_file_tool(
                raw_tools, files_needing_tool
            )
        raw_tools = _with_approval_stand_ins(
            self, self._add_skill_loader_tool(raw_tools)
        )
        parsed_tools = parse_tools(raw_tools)

        agent_info = {
            "id": self.id,
            "role": self.role,
            "goal": self.goal,
            "backstory": self.backstory,
            "tools": raw_tools,
            "verbose": self.verbose,
        }

        prompt, stop_words, rpm_limit_fn = self._build_execution_prompt(raw_tools)

        if _is_resuming_agent_executor(self.agent_executor):
            executor = self.agent_executor
            if not isinstance(self.llm, BaseLLM):
                raise RuntimeError(
                    "LLM must be resolved before resuming agent executor."
                )
            executor.llm = self.llm
            executor.tools = parsed_tools
            executor.tools_names = get_tool_names(parsed_tools)
            executor.tools_description = render_text_description_and_args(parsed_tools)
            executor.original_tools = raw_tools
            executor.prompt = prompt
            executor.response_model = response_format
            executor.stop_words = stop_words
            executor.tools_handler = self.tools_handler
            executor.step_callback = self.step_callback
            executor.function_calling_llm = cast(
                BaseLLM | None, self.function_calling_llm
            )
            executor.respect_context_window = self.respect_context_window
            executor.use_better_compaction = self.use_better_compaction
            executor.request_within_rpm_limit = rpm_limit_fn
            executor.callbacks = [TokenCalcHandler(self._token_process)]
        else:
            executor = AgentExecutor(
                llm=cast(BaseLLM, self.llm),
                agent=self,
                prompt=prompt,
                max_iter=self.max_iter,
                tools=parsed_tools,
                tools_names=get_tool_names(parsed_tools),
                stop_words=stop_words,
                tools_description=render_text_description_and_args(parsed_tools),
                tools_handler=self.tools_handler,
                original_tools=raw_tools,
                step_callback=self.step_callback,
                function_calling_llm=self.function_calling_llm,
                respect_context_window=self.respect_context_window,
                use_better_compaction=self.use_better_compaction,
                request_within_rpm_limit=rpm_limit_fn,
                callbacks=[TokenCalcHandler(self._token_process)],
                response_model=response_format,
            )

        if self._resume_executor_state is not None:
            executor.resume_from_state(self._resume_executor_state)
            self._resume_executor_state = None
        self._kickoff_executor = executor
        # One limit for the whole kickoff, guardrail retries included.
        validate_max_execution_time(self.max_execution_time)
        executor.stop_after(self.max_execution_time)

        if files_listing := describe_input_files(
            native_files, files_needing_tool, read_file_name
        ):
            formatted_messages += "\n\n" + files_listing

        if spreadsheets.overview:
            formatted_messages += "\n\n" + spreadsheets.overview

        if agent_memory is not None:
            try:
                crewai_event_bus.emit(
                    self,
                    event=MemoryRetrievalStartedEvent(
                        task_id=None,
                        source_type="agent_kickoff",
                        from_agent=self,
                    ),
                )
                start_time = time.time()
                matches = agent_memory.recall(recall_text, limit=20)
                memory_block = ""
                if matches:
                    memory_block = "Relevant memories:\n" + "\n".join(
                        m.format() for m in matches
                    )
                if memory_block:
                    formatted_messages += "\n\n" + I18N_DEFAULT.slice("memory").format(
                        memory=memory_block
                    )
                crewai_event_bus.emit(
                    self,
                    event=MemoryRetrievalCompletedEvent(
                        task_id=None,
                        memory_content=memory_block,
                        retrieval_time_ms=(time.time() - start_time) * 1000,
                        source_type="agent_kickoff",
                        from_agent=self,
                    ),
                )
            except Exception as e:
                crewai_event_bus.emit(
                    self,
                    event=MemoryRetrievalFailedEvent(
                        task_id=None,
                        source_type="agent_kickoff",
                        from_agent=self,
                        error=str(e),
                    ),
                )
                # a deny aborts the kickoff; any other failure degrades to no memory
                if isinstance(e, HookAborted):
                    raise

        inputs: dict[str, Any] = {
            "input": formatted_messages,
            "tool_names": get_tool_names(parsed_tools),
            "tools": render_text_description_and_args(parsed_tools),
        }
        # Only what the model takes is attached: read_file reads the rest, and a
        # model that takes no files at all refuses any message carrying one.
        attached = {
            name: file
            for name, file in all_files.items()
            if name not in files_needing_tool
        }
        if attached:
            inputs["files"] = attached
        if history:
            inputs["history"] = history
        if trailing:
            inputs["trailing"] = trailing

        return executor, inputs, agent_info, parsed_tools

    def __copy__(self) -> Self:
        copied = super().__copy__()
        copied._conversation_flow = None
        # A copy starts idle; it does not share a kickoff that is running.
        copied._kickoff_executor = None
        copied._current_run = None
        return copied

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        # Sessions contain locks and a loader bound to their original Agent.
        return BaseModel.__deepcopy__(self.__copy__(), memo)

    def _restore_runtime(self, state: RuntimeState) -> None:
        """Re-create runtime objects, and a conversation, after a restore.

        A conversational Agent's history lives in its conversation Flow, which
        the checkpoint stores next to the Agent under the Agent's role. It is
        applied when ``as_flow()`` builds the Flow, so the next turn continues
        that conversation. Its turns, not a half-finished kickoff, are what
        the conversation resumes from.

        Args:
            state: The restored RuntimeState.
        """
        from crewai.flow.flow import Flow

        super()._restore_runtime(state)
        if not self.conversational:
            return
        self._resume_executor_state = None
        # The restored state itself, not a copy of its lineage, so the
        # branch ``fork`` gives it after the restore applies to the next turn.
        self._restored_conversation_lineage = state
        self._restored_conversation_state = next(
            (
                entity.checkpoint_state
                for entity in state.root
                if isinstance(entity, Flow)
                and entity.name == self.role
                and entity.checkpoint_state is not None
            ),
            None,
        )

    def as_flow(self) -> Flow[Any]:
        """Return this Agent's conversational Flow session.

        Requires ``conversational=True``. Reuse the returned Flow for multiple
        turns, or configure its persistence to restore sessions across processes.
        Direct ``kickoff`` calls remain independent executions.
        """
        if not self.conversational:
            raise ValueError("Agent conversations require conversational=True")
        with _conversation_flow_lock:
            if self._conversation_flow is None:
                from crewai.agent.conversation import agent_flow

                flow_cls = agent_flow(
                    lambda: self,
                    name=self.role,
                    state=self.state,
                    external_editable_state=self.external_editable_state,
                    approvals=bool(self.tools_requiring_approval),
                )

                def _build() -> Flow[Any]:
                    # The Flow registers itself in the current runtime state
                    # when created. Each turn runs in its own state, so keep
                    # it out of the caller's, where a later unrelated kickoff
                    # would checkpoint it.
                    crewai_event_bus.reset_runtime_state()
                    return flow_cls(checkpoint=self.checkpoint)

                self._conversation_flow = contextvars.copy_context().run(_build)
                if self._restored_conversation_state is not None:
                    self._conversation_flow._restore_state(
                        self._restored_conversation_state
                    )
                    self._restored_conversation_state = None
                if self._restored_conversation_lineage is not None:
                    # The next turn's checkpoints chain onto the restored one.
                    object.__setattr__(
                        self._conversation_flow,
                        "_last_turn_lineage",
                        self._restored_conversation_lineage,
                    )
                    self._restored_conversation_lineage = None
        return cast("Flow[Any]", self._conversation_flow)

    def handle_turn(self, message: str, **kwargs: Any) -> Any:
        """Run a turn with the history of this Agent conversation.

        ``kwargs`` are forwarded to ``Flow.handle_turn``, including session and
        persistence restore options. One Agent owns one session; use a new Agent
        for another session. Overlapping turns on one Agent are rejected.
        """
        flow = self.as_flow()
        Telemetry().feature_usage_span("standalone_agent:handle_turn")
        context = contextvars.copy_context()
        if not self.verbose:
            context.run(set_suppress_console_output, True)
        return context.run(flow.handle_turn, message, **kwargs)

    def chat(self, *, tui: bool = False, **kwargs: Any) -> None:
        """Start a conversation using the same options as Flow.chat.

        Requires ``conversational=True``. Use ``tui=True`` for the terminal UI,
        or omit it for a plain REPL. Other options are forwarded to Flow.chat.
        """
        flow = self.as_flow()
        Telemetry().feature_usage_span(
            "standalone_agent:chat:tui" if tui else "standalone_agent:chat:repl"
        )
        context = contextvars.copy_context()
        if not self.verbose and not tui:
            context.run(set_suppress_console_output, True)
        context.run(flow.chat, tui=tui, **kwargs)

    def kickoff(
        self,
        messages: str | list[LLMMessage],
        response_format: type[Any] | None = None,
        input_files: dict[str, FileInput] | None = None,
        from_checkpoint: CheckpointConfig | None = None,
        artifact: Artifact | bool | None = None,
    ) -> LiteAgentOutput | Coroutine[Any, Any, LiteAgentOutput]:
        """Execute the agent with the given messages using the AgentExecutor.

        This method provides standalone agent execution without requiring a Crew.
        It supports tools, response formatting, guardrails, and file inputs.

        When called from within a Flow (sync or async method), this automatically
        detects the event loop and returns a coroutine that the Flow framework
        awaits. Users don't need to handle async explicitly.

        Args:
            messages: Either a string query or a list of message dictionaries.
                     If a string is provided, it will be converted to a user message.
                     If a list is provided, each dict should have 'role' and 'content' keys.
                     Messages can include a 'files' field with file inputs.
                     The last ``user`` message is the request the agent answers;
                     every other message keeps its role and its place around it,
                     so a list that trails off in assistant or tool messages
                     still asks the user's question and still delivers those
                     turns after it. With no ``user`` message the last one is
                     the request.
            response_format: Optional Pydantic model for structured output.
            input_files: Optional dict of named files to attach to the message.
                   Files can be paths, bytes, or File objects from crewai_files.
            from_checkpoint: Optional checkpoint config. If ``restore_from``
                is set, the agent resumes from that checkpoint. Remaining
                config fields enable checkpointing for the run.
            artifact: Optional artifact to save the final output as. The
                saved version is on the result's ``artifact``. True names it
                after the running flow method, or else the agent's role, and
                picks the kind from the output.

        Returns:
            LiteAgentOutput: The result of the agent execution.
            When inside a Flow, returns a coroutine that resolves to LiteAgentOutput.

        Note:
            For explicit async usage outside of Flow, use kickoff_async() directly.
        """
        restored = apply_checkpoint(self, from_checkpoint)
        if restored is not None:
            return restored.kickoff(  # type: ignore[no-any-return]
                messages=messages,
                response_format=response_format,
                input_files=input_files,
                artifact=artifact,
            )

        if isinstance(artifact, Artifact):
            check_artifact_source(artifact)
        if is_inside_event_loop():
            return self.kickoff_async(
                messages, response_format, input_files, artifact=artifact
            )

        if has_choice(self):
            execution_token = begin_execution()
            try:
                run = routed(self, messages)
                if self.knowledge_sources and self.knowledge is None:
                    # On this agent: an index built on the copy would not be kept.
                    self.set_knowledge()
                    run.knowledge = self.knowledge
                with streaming_like(self, run):
                    return Agent.kickoff(
                        run, messages, response_format, input_files, artifact=artifact
                    )
            finally:
                end_execution(execution_token)

        spreadsheets = read_spreadsheet_inputs(kickoff_input_text(messages))
        execution_token = begin_execution()
        scope = enter_spreadsheet_scope(spreadsheets)
        try:
            executor, inputs, agent_info, parsed_tools = self._prepare_kickoff(
                messages, response_format, input_files, spreadsheets
            )

            try:
                if self._resume_kickoff:
                    self._resume_kickoff = False
                else:
                    started_event = LiteAgentExecutionStartedEvent(
                        agent_info=agent_info,
                        tools=parsed_tools,
                        messages=messages,
                    )
                    crewai_event_bus.emit(self, event=started_event)
                    self._kickoff_event_id = started_event.event_id

                with self._counting_usage():
                    usage_baseline = self._current_usage_summary()
                    output = self._execute_and_build_output(
                        executor, inputs, response_format, usage_baseline
                    )
                    return self._finalize_kickoff(
                        output,
                        executor,
                        inputs,
                        response_format,
                        messages,
                        agent_info,
                        usage_baseline,
                        artifact,
                    )

            except Exception as e:
                self._emit_kickoff_error(agent_info, e)
        finally:
            self._kickoff_executor = None
            exit_spreadsheet_scope(scope)
            end_execution(execution_token)

    def _finalize_kickoff(
        self,
        output: LiteAgentOutput,
        executor: AgentExecutor,
        inputs: dict[str, str],
        response_format: type[Any] | None,
        messages: str | list[LLMMessage],
        agent_info: dict[str, Any],
        usage_baseline: UsageMetrics | None = None,
        artifact: Artifact | bool | None = None,
    ) -> LiteAgentOutput:
        """Apply guardrails, save the artifact and memory, and emit completion.

        Args:
            output: The execution output.
            executor: The agent executor.
            inputs: The execution inputs.
            response_format: Optional response format.
            messages: The original messages.
            agent_info: Agent metadata for events.
            usage_baseline: Usage snapshot taken at kickoff start, so retries
                report per-call usage relative to it.
            artifact: Optional artifact to save the output as.

        Returns:
            The finalized output.
        """
        output = self._guard_kickoff_output(
            output, executor, inputs, response_format, usage_baseline
        )
        if artifact:
            self._save_kickoff_artifact(output, artifact)
        return self._complete_kickoff(output, messages, agent_info)

    async def _afinalize_kickoff(
        self,
        output: LiteAgentOutput,
        executor: AgentExecutor,
        inputs: dict[str, str],
        response_format: type[Any] | None,
        messages: str | list[LLMMessage],
        agent_info: dict[str, Any],
        usage_baseline: UsageMetrics | None = None,
        artifact: Artifact | bool | None = None,
    ) -> LiteAgentOutput:
        """Async :meth:`_finalize_kickoff`: guards and saves off the event loop."""
        # A guardrail retry re-invokes the executor synchronously, which
        # cannot run on the loop.
        output = await asyncio.to_thread(
            self._guard_kickoff_output,
            output,
            executor,
            inputs,
            response_format,
            usage_baseline,
        )
        if artifact:
            # A store may upload over the network; keep the loop free.
            await asyncio.to_thread(self._save_kickoff_artifact, output, artifact)
        return self._complete_kickoff(output, messages, agent_info)

    def _guard_kickoff_output(
        self,
        output: LiteAgentOutput,
        executor: AgentExecutor,
        inputs: dict[str, str],
        response_format: type[Any] | None,
        usage_baseline: UsageMetrics | None,
    ) -> LiteAgentOutput:
        run = _approval_run_of(self)
        # A run stopped for an approval has no answer to check yet.
        if self.guardrail is None or (run is not None and run.requested):
            return output
        return self._process_kickoff_guardrail(
            output=output,
            executor=executor,
            inputs=inputs,
            response_format=response_format,
            usage_baseline=usage_baseline,
        )

    def _save_kickoff_artifact(
        self,
        output: LiteAgentOutput,
        artifact: Artifact | bool,
    ) -> None:
        """Save the output as ``artifact`` onto ``output.artifact``; logs failures."""
        from crewai.flow.flow_context import current_flow_method_name

        content = output.pydantic.model_dump_json() if output.pydantic else output.raw
        # Inside a flow the method name is the stable name across reruns.
        method = current_flow_method_name.get()
        name = method if method != "unknown" else self.role
        try:
            output.artifact = save_output_artifact(
                artifact,
                content=content,
                name=name,
                from_agent=self,
            )
        except Exception as e:
            # A failed save never fails the run, same as Task(artifact=).
            logging.getLogger(__name__).warning("Failed to save artifact: %s", e)

    def _complete_kickoff(
        self,
        output: LiteAgentOutput,
        messages: str | list[LLMMessage],
        agent_info: dict[str, Any],
    ) -> LiteAgentOutput:
        self._save_kickoff_to_memory(messages, output.raw)
        crewai_event_bus.emit(
            self,
            event=LiteAgentExecutionCompletedEvent(
                agent_info=agent_info,
                output=output.raw,
            ),
        )
        return output

    def _emit_kickoff_error(self, agent_info: dict[str, Any], e: Exception) -> NoReturn:
        """Emit a kickoff error event and re-raise."""
        crewai_event_bus.emit(
            self,
            event=LiteAgentExecutionErrorEvent(
                agent_info=agent_info,
                error=str(e),
            ),
        )
        raise e

    def _save_kickoff_to_memory(
        self, messages: str | list[LLMMessage], output_text: str
    ) -> None:
        """Save kickoff result to memory. No-op if agent has no memory."""
        agent_memory = getattr(self, "memory", None)
        if agent_memory is None:
            return
        try:
            if isinstance(messages, str):
                input_str = messages
            else:
                input_str = (
                    "\n".join(
                        message_content_text(msg)
                        for msg in messages
                        if msg.get("content")
                    )
                    or "User request"
                )
            raw = f"Input: {input_str}\nAgent: {self.role}\nResult: {output_text}"
            extracted = agent_memory.extract_memories(raw)
            if extracted:
                agent_memory.remember_many(extracted)
        except HookAborted:
            raise
        except Exception as e:
            self._logger.log("error", f"Failed to save kickoff result to memory: {e}")

    def _counting_usage(self) -> AbstractContextManager[Any]:
        """Counts this run's calls apart from others on the same LLM."""
        # An LLM with a summary of its own may not count its calls the usual way.
        if (
            isinstance(self.llm, BaseLLM)
            and getattr(type(self.llm), "get_token_usage_summary", None)
            is BaseLLM.get_token_usage_summary
        ):
            return count_run_usage(self.llm)
        return nullcontext()

    def _current_usage_summary(self) -> UsageMetrics:
        """Usage so far, in this run or else over the LLM's lifetime.

        A run's usage is the delta between two of these.
        """
        if isinstance(self.llm, BaseLLM):
            return run_usage(self.llm) or self.llm.get_token_usage_summary()
        return self._token_process.get_summary()

    def _build_output_from_result(
        self,
        result: dict[str, Any],
        executor: AgentExecutor,
        response_format: type[Any] | None = None,
        usage_baseline: UsageMetrics | None = None,
        kickoff_failures: list[ToolFailureRecord] | None = None,
    ) -> LiteAgentOutput:
        """Build a LiteAgentOutput from an executor result dict.

        Shared logic used by both sync and async execution paths.

        Args:
            result: The result dictionary from executor.invoke / invoke_async.
            executor: The executor instance.
            response_format: Optional response format.
            usage_baseline: Usage snapshot taken at kickoff start. When given,
                the output carries only this call's usage (the delta) instead
                of the LLM instance's cumulative lifetime counters.

        Returns:
            LiteAgentOutput with raw output, formatted result, and metrics.
        """
        output = result.get("output", "")

        formatted_result: BaseModel | None = None
        raw_output: str

        if isinstance(output, BaseModel):
            formatted_result = output
            raw_output = output.model_dump_json()
        elif response_format:
            raw_output = str(output) if not isinstance(output, str) else output
            try:
                formatted_result = response_format.model_validate_json(raw_output)
            except ValidationError:
                # Direct JSON validation failed; fall back to converter-based parsing below.
                formatted_result = None

            if formatted_result is None:
                try:
                    model_schema = generate_model_description(response_format)
                    schema = json.dumps(model_schema, indent=2)
                    instructions = I18N_DEFAULT.slice(
                        "formatted_task_instructions"
                    ).format(output_format=schema)

                    converter = Converter(
                        llm=cast(BaseLLM, self.llm),
                        text=raw_output,
                        model=response_format,
                        instructions=instructions,
                    )

                    conversion_result = converter.to_pydantic()
                    if isinstance(conversion_result, BaseModel):
                        formatted_result = conversion_result
                except ConverterError:
                    # Conversion failure is non-fatal; raw output is preserved below.
                    pass
        else:
            raw_output = str(output) if not isinstance(output, str) else output

        usage_metrics = self._current_usage_summary()
        if usage_baseline is not None:
            usage_metrics = usage_metrics.delta_since(usage_baseline)
        if self._routing_usage is not None:
            usage_metrics.add_usage_metrics(self._routing_usage)

        raw_str = (
            raw_output
            if isinstance(raw_output, str)
            else raw_output.model_dump_json()
            if isinstance(raw_output, BaseModel)
            else str(raw_output)
        )

        todo_results = LiteAgentOutput.from_todo_items(executor.state.todos.items)

        agent_output = LiteAgentOutput(
            raw=raw_str,
            pydantic=formatted_result,
            agent_role=self.role,
            usage_metrics=usage_metrics.model_dump() if usage_metrics else None,
            messages=list(executor.state.messages),
            plan=executor.state.plan,
            todos=todo_results,
            replan_count=executor.state.replan_count,
            last_replan_reason=executor.state.last_replan_reason,
            tool_failures=list(kickoff_failures or []),
        )
        # Match the names tool calls carry: native tool calling registers a
        # second tool whose name collides as `<name>_2`.
        registered = getattr(executor, "_tool_name_mapping", None) or {
            sanitize_tool_name(tool.name): tool for tool in executor.original_tools
        }
        agent_output._step_tool_messages = list(
            getattr(executor, "_step_tool_messages", [])
        )
        agent_output._withheld_call_ids = _withheld_tool_call_ids(
            [*agent_output.messages, *agent_output._step_tool_messages],
            {
                name
                for name, tool in registered.items()
                if not getattr(tool, "keep_across_turns", True)
            },
            getattr(executor, "_withheld_artifact_aliases", set()),
        )
        agent_output._context_compacted = getattr(executor, "_context_compacted", False)
        return agent_output

    def _execute_and_build_output(
        self,
        executor: AgentExecutor,
        inputs: dict[str, str],
        response_format: type[Any] | None = None,
        usage_baseline: UsageMetrics | None = None,
    ) -> LiteAgentOutput:
        """Execute the agent synchronously and build the output object."""
        with tool_failure_collector() as kickoff_failures:
            result = self._invoke_within_time_limit(executor, inputs)
        return self._build_output_from_result(
            result, executor, response_format, usage_baseline, kickoff_failures
        )

    async def _execute_and_build_output_async(
        self,
        executor: AgentExecutor,
        inputs: dict[str, str],
        response_format: type[Any] | None = None,
        usage_baseline: UsageMetrics | None = None,
    ) -> LiteAgentOutput:
        """Execute the agent asynchronously and build the output object."""
        with tool_failure_collector() as kickoff_failures:
            with run_scope((TimeoutError, asyncio.CancelledError)):
                try:
                    result = await asyncio.wait_for(
                        executor.invoke_async(inputs), timeout=executor.time_left()
                    )
                except RunAbandonedError:
                    raise
                except (asyncio.TimeoutError, TimeoutError) as e:
                    raise self._kickoff_timeout_error() from e
        return self._build_output_from_result(
            result, executor, response_format, usage_baseline, kickoff_failures
        )

    def _invoke_within_time_limit(
        self, executor: AgentExecutor, inputs: dict[str, str]
    ) -> dict[str, Any]:
        """Invoke ``executor``, raising TimeoutError once the kickoff's time is up.

        The limit covers the whole kickoff: a guardrail retry gets what is left
        of it, not a fresh one.
        """
        time_left = executor.time_left()
        if time_left is None:
            return cast(dict[str, Any], executor.invoke(inputs))
        if time_left <= 0:
            raise self._kickoff_timeout_error()
        with run_scope((TimeoutError, asyncio.CancelledError)):
            ctx = contextvars.copy_context()
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future = pool.submit(ctx.run, executor.invoke, inputs)
                try:
                    return cast(dict[str, Any], future.result(timeout=time_left))
                except (concurrent.futures.TimeoutError, TimeoutError) as e:
                    # The worker cannot be stopped from here: the executor ends the
                    # run itself before its next step.
                    future.cancel()
                    raise self._kickoff_timeout_error() from e
            finally:
                # shutdown(wait=True) would block until the timed-out run returns.
                pool.shutdown(wait=False, cancel_futures=True)

    async def _abuild_knowledge(self) -> None:
        """Index ``knowledge_sources`` once, off the event loop.

        Indexing embeds every source over the network.
        """
        if self.knowledge_sources and self.knowledge is None:
            await asyncio.to_thread(self.set_knowledge)

    def _kickoff_timeout_error(self) -> TimeoutError:
        return TimeoutError(
            f"Agent '{self.role}' timed out after {self.max_execution_time} "
            "seconds. Consider increasing max_execution_time."
        )

    def _process_kickoff_guardrail(
        self,
        output: LiteAgentOutput,
        executor: AgentExecutor,
        inputs: dict[str, str],
        response_format: type[Any] | None = None,
        retry_count: int = 0,
        usage_baseline: UsageMetrics | None = None,
    ) -> LiteAgentOutput:
        """Process guardrail for kickoff execution with retry logic.

        Args:
            output: Current agent output.
            executor: The executor instance.
            inputs: Input dictionary for re-execution.
            response_format: Optional response format.
            retry_count: Current retry count.
            usage_baseline: Usage snapshot taken at kickoff start, so a
                retried output reports the whole call's usage, not just the
                last attempt's.

        Returns:
            Validated/updated output.
        """
        guardrail_callable: GuardrailCallable
        if isinstance(self.guardrail, str):
            from crewai.tasks.llm_guardrail import LLMGuardrail

            guardrail_callable = cast(
                GuardrailCallable,
                LLMGuardrail(description=self.guardrail, llm=cast(BaseLLM, self.llm)),
            )
        elif callable(self.guardrail):
            guardrail_callable = self.guardrail
        else:
            return output

        guardrail_result = process_guardrail(
            output=output,
            guardrail=guardrail_callable,
            retry_count=retry_count,
            event_source=self,
            from_agent=self,
        )

        if not guardrail_result.success:
            if retry_count >= self.guardrail_max_retries:
                raise ValueError(
                    f"Agent's guardrail failed validation after {self.guardrail_max_retries} retries. "
                    f"Last error: {guardrail_result.error}"
                )

            # A validator's words reach the model as data about its answer,
            # in a block they cannot close, not as a new request to act on.
            feedback = guardrail_result.error or "Guardrail validation failed"
            executor.stage_feedback_retry(
                I18N_DEFAULT.errors("guardrail_feedback").format(
                    feedback=feedback.replace("<", "&lt;")
                )
            )

            retried = self._execute_and_build_output(
                executor, inputs, response_format, usage_baseline
            )
            # The retry opens its own collector, so carry the blocked attempt's
            # failures forward or they vanish from the final output.
            retried.tool_failures = merge_tool_failures(
                output.tool_failures, retried.tool_failures
            )
            output = retried

            return self._process_kickoff_guardrail(
                output=output,
                executor=executor,
                inputs=inputs,
                response_format=response_format,
                retry_count=retry_count + 1,
                usage_baseline=usage_baseline,
            )

        if guardrail_result.result is not None:
            if isinstance(guardrail_result.result, str):
                output.raw = guardrail_result.result
            elif isinstance(guardrail_result.result, BaseModel):
                output.pydantic = guardrail_result.result

        return output

    async def kickoff_async(
        self,
        messages: str | list[LLMMessage],
        response_format: type[Any] | None = None,
        input_files: dict[str, FileInput] | None = None,
        from_checkpoint: CheckpointConfig | None = None,
        artifact: Artifact | bool | None = None,
    ) -> LiteAgentOutput:
        """Execute the agent asynchronously with the given messages.

        This is the async version of the kickoff method that uses native async
        execution. It is designed for use within async contexts, such as when
        called from within an async Flow method.

        Args:
            messages: Either a string query or a list of message dictionaries.
                     If a string is provided, it will be converted to a user message.
                     If a list is provided, each dict should have 'role' and 'content' keys.
                     Messages can include a 'files' field with file inputs.
                     The last ``user`` message is the request the agent answers;
                     every other message keeps its role and its place around it,
                     so a list that trails off in assistant or tool messages
                     still asks the user's question and still delivers those
                     turns after it. With no ``user`` message the last one is
                     the request.
            response_format: Optional Pydantic model for structured output.
            input_files: Optional dict of named files to attach to the message.
                   Files can be paths, bytes, or File objects from crewai_files.
            from_checkpoint: Optional checkpoint config. If ``restore_from``
                is set, the agent resumes from that checkpoint.
            artifact: Optional artifact to save the final output as.

        Returns:
            LiteAgentOutput: The result of the agent execution.
        """
        restored = apply_checkpoint(self, from_checkpoint)
        if restored is not None:
            return await restored.kickoff_async(  # type: ignore[no-any-return]
                messages=messages,
                response_format=response_format,
                input_files=input_files,
                artifact=artifact,
            )

        if isinstance(artifact, Artifact):
            check_artifact_source(artifact)

        await self._abuild_knowledge()
        if has_choice(self):
            execution_token = begin_execution()
            try:
                routed_agent = await asyncio.to_thread(routed, self, messages)
                with streaming_like(self, routed_agent):
                    return await Agent.kickoff_async(
                        routed_agent,
                        messages,
                        response_format,
                        input_files,
                        artifact=artifact,
                    )
            finally:
                end_execution(execution_token)

        # Downloading and parsing block, so they stay off the event loop.
        spreadsheets = await asyncio.to_thread(
            read_spreadsheet_inputs, kickoff_input_text(messages)
        )
        execution_token = begin_execution()
        scope = enter_spreadsheet_scope(spreadsheets)
        try:
            executor, inputs, agent_info, parsed_tools = self._prepare_kickoff(
                messages, response_format, input_files, spreadsheets
            )

            try:
                if self._resume_kickoff:
                    self._resume_kickoff = False
                else:
                    started_event = LiteAgentExecutionStartedEvent(
                        agent_info=agent_info,
                        tools=parsed_tools,
                        messages=messages,
                    )
                    crewai_event_bus.emit(self, event=started_event)
                    self._kickoff_event_id = started_event.event_id

                run = _approval_run_of(self)
                if run is not None and (answered := run.answered) is not None:
                    # Used up, so the same agent started again in this run
                    # doesn't run the call twice.
                    run.answered = None
                    # Off the loop, like the loop's own tool calls: a tool may
                    # run a coroutine with asyncio.run, as MCP tools do.
                    run.told.extend(
                        await asyncio.to_thread(
                            _answered_call_messages, executor, *answered
                        )
                    )
                    inputs["trailing"] = [*inputs.get("trailing", []), *run.told]

                with self._counting_usage():
                    usage_baseline = self._current_usage_summary()
                    output = await self._execute_and_build_output_async(
                        executor, inputs, response_format, usage_baseline
                    )
                    return await self._afinalize_kickoff(
                        output,
                        executor,
                        inputs,
                        response_format,
                        messages,
                        agent_info,
                        usage_baseline,
                        artifact,
                    )

            except Exception as e:
                self._emit_kickoff_error(agent_info, e)
        finally:
            self._kickoff_executor = None
            exit_spreadsheet_scope(scope)
            end_execution(execution_token)

    async def akickoff(
        self,
        messages: str | list[LLMMessage],
        response_format: type[Any] | None = None,
        input_files: dict[str, FileInput] | None = None,
        from_checkpoint: CheckpointConfig | None = None,
        artifact: Artifact | bool | None = None,
    ) -> LiteAgentOutput:
        """Async version of kickoff. Alias for kickoff_async.

        Args:
            messages: Either a string query or a list of message dictionaries.
            response_format: Optional Pydantic model for structured output.
            input_files: Optional dict of named files to attach to the message.
            from_checkpoint: Optional checkpoint config. If ``restore_from``
                is set, the agent resumes from that checkpoint.
            artifact: Optional artifact to save the final output as.

        Returns:
            LiteAgentOutput: The result of the agent execution.
        """
        return await self.kickoff_async(
            messages,
            response_format,
            input_files,
            from_checkpoint=from_checkpoint,
            artifact=artifact,
        )
