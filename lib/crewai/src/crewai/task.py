from __future__ import annotations

import asyncio
from collections.abc import Sequence
from concurrent.futures import Future
import contextvars
from copy import copy as shallow_copy, deepcopy
import datetime
from hashlib import md5
import inspect
import json
import logging
from pathlib import Path, PureWindowsPath
import re
import sys
import threading
from typing import (
    Annotated,
    Any,
    ClassVar,
    cast,
    get_args,
    get_origin,
)
import uuid
import warnings

from pydantic import (
    UUID4,
    BaseModel,
    BeforeValidator,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.functional_serializers import PlainSerializer
from pydantic_core import PydanticCustomError
from typing_extensions import Self

from crewai.agents.agent_builder.base_agent import AgentRef, BaseAgent, _resolve_agent
from crewai.artifacts import (
    Artifact,
    SavedArtifact,
    check_artifact_source,
    save_output_artifact,
)
from crewai.context import reset_current_task_id, set_current_task_id
from crewai.core.providers.content_processor import process_content
from crewai.events.event_bus import crewai_event_bus
from crewai.events.event_context import resume_task_scope
from crewai.events.types.task_events import (
    TaskCompletedEvent,
    TaskFailedEvent,
    TaskStartedEvent,
)
from crewai.llms.base_llm import BaseLLM
from crewai.security import Fingerprint, SecurityConfig
from crewai.tasks.output_format import OutputFormat
from crewai.tasks.task_output import TaskOutput
from crewai.tools.base_tool import BaseTool
from crewai.tools.tool_failure import (
    ToolFailurePolicy,
    ToolFailureRecord,
    merge_tool_failures,
    tool_failure_collector,
)
from crewai.utilities.config import process_config
from crewai.utilities.constants import NOT_SPECIFIED, _NotSpecified
from crewai.utilities.converter import (
    Converter,
    async_convert_to_model,
    convert_to_model,
    validate_model,
)
from crewai.utilities.file_store import (
    clear_task_files,
    get_all_files,
    store_task_files,
)
from crewai.utilities.message_utils import run_messages


try:
    from crewai_files import FileInput, FilePath

    HAS_CREWAI_FILES = True
except ImportError:
    FileInput = Any  # type: ignore[misc,assignment]
    HAS_CREWAI_FILES = False


from crewai_core.printer import PRINTER

from crewai.types.callback import SerializableCallable
from crewai.utilities.guardrail import (
    process_guardrail,
    serialize_guardrail_for_json,
    serialize_guardrails_for_json,
)
from crewai.utilities.guardrail_types import (
    GuardrailCallable,
    GuardrailType,
    GuardrailsType,
)
from crewai.utilities.i18n import I18N_DEFAULT
from crewai.utilities.input_files import describe_input_files, split_files_for_llm
from crewai.utilities.string_utils import interpolate_only


_MODEL_CLASS_KEY = "x-crewai-class"


def _serialize_model_class(v: type[BaseModel] | None) -> dict[str, Any] | None:
    """Serialize a Pydantic model class reference to its JSON schema.

    The schema also names the class as ``module:qualname``, so a restore can
    return the class itself rather than a look-alike built from the schema.
    """
    if not v:
        return None
    schema = v.model_json_schema()
    schema[_MODEL_CLASS_KEY] = f"{v.__module__}:{v.__qualname__}"
    return schema


def _loaded_model_class(path: Any) -> type[BaseModel] | None:
    """Return the model class a ``module:qualname`` names, if already loaded.

    Nothing is imported, and names are read from each ``__dict__`` rather
    than looked up with ``getattr()``, so a module's ``__getattr__`` hook
    never runs and checkpoint data cannot run module code. See
    ``crewai.events.types.task_events._resolve_exception_class``.
    """
    if not isinstance(path, str):
        return None
    module_name, _, qualname = path.partition(":")
    resolved: Any = sys.modules.get(module_name)
    for attribute in qualname.split("."):
        namespace = getattr(resolved, "__dict__", None)
        if namespace is None:
            return None
        resolved = namespace.get(attribute)
    if isinstance(resolved, type) and issubclass(resolved, BaseModel):
        return resolved
    return None


def _deserialize_model_class(v: Any) -> type[BaseModel] | None:
    """Hydrate a model class reference from checkpoint data.

    Returns the original class when its module is loaded. Otherwise the class
    is rebuilt from the JSON schema: it validates the same data, but is not
    the original class, so ``isinstance`` checks against it fail.
    """
    if v is None or isinstance(v, type):
        return v
    if isinstance(v, dict):
        original = _loaded_model_class(v.get(_MODEL_CLASS_KEY))
        if original is not None:
            return original
        from crewai.utilities.pydantic_schema_utils import create_model_from_schema

        schema = {k: val for k, val in v.items() if k != _MODEL_CLASS_KEY}
        return create_model_from_schema(schema)
    return None


def _path_anchor(path: str) -> int:
    """Rank how *path* is anchored: 0 relative, 1 drive-relative (``C:x``),
    2 rooted (``/x``, ``\\x``, ``C:\\x``, or UNC)."""
    windows_path = PureWindowsPath(path)
    if path.startswith(("/", "\\")) or windows_path.root:
        return 2
    return 1 if windows_path.drive else 0


def _has_parent_segment(path: str) -> bool:
    """Whether *path* has a ``..`` segment, splitting on ``/``, ``\\`` and ``:``.

    Splitting on ``:`` also covers drive and stream forms (``C:..``,
    ``..::$DATA``). Windows trims trailing dots and spaces from names, so a
    segment made only of dots and spaces (``...``, ``.. ``) counts too.
    ``a..b`` does not."""
    return any(
        part.count(".") >= 2 and not part.strip(". ")
        for part in re.split(r"[\\/:]", path)
    )


class Task(BaseModel):
    """Class that represents a task to be executed.

    Each task must have a description, an expected output and an agent responsible for execution.

    Attributes:
        agent: Agent responsible for task execution. Represents entity performing task.
        async_execution: Boolean flag indicating asynchronous task execution.
        callback: Function/object executed post task completion for additional actions.
        config: Dictionary containing task-specific configuration parameters.
        context: List of Task instances providing task context or input data.
        description: Descriptive text detailing task's purpose and execution.
        expected_output: Clear definition of expected task outcome.
        output_file: File path for storing task output.
        create_directory: Whether to create the directory for output_file if it doesn't exist.
        output_json: Pydantic model for structuring JSON output.
        output_pydantic: Pydantic model for task output.
        security_config: Security configuration including fingerprinting.
        tools: List of tools/resources limited for task execution.
        allow_crewai_trigger_context: Optional flag to control crewai_trigger_payload injection.
                              None (default): Auto-inject for first task only.
                              True: Always inject trigger payload for this task.
                              False: Never inject trigger payload, even for first task.
    """

    __hash__ = object.__hash__
    logger: ClassVar[logging.Logger] = logging.getLogger(__name__)
    used_tools: int = 0
    tools_errors: int = 0
    delegations: int = 0
    name: str | None = Field(default=None)
    prompt_context: str | None = None
    description: str = Field(description="Description of the actual task.")
    expected_output: str = Field(
        description="Clear definition of expected output for the task."
    )
    config: dict[str, Any] | None = Field(
        description="Configuration for the agent",
        default=None,
    )
    callback: SerializableCallable | None = Field(
        description="Callback to be executed after the task is completed.", default=None
    )
    agent: Annotated[
        AgentRef | None,
        BeforeValidator(_resolve_agent),
    ] = Field(description="Agent responsible for execution the task.", default=None)
    context: list[Task] | None | _NotSpecified = Field(
        description="Other tasks that will have their output used as context for this task.",
        default=NOT_SPECIFIED,
    )
    async_execution: bool | None = Field(
        description="Whether the task should be executed asynchronously or not.",
        default=False,
    )
    output_json: Annotated[
        type[BaseModel] | None,
        BeforeValidator(_deserialize_model_class),
        PlainSerializer(
            _serialize_model_class, return_type=dict | None, when_used="json"
        ),
    ] = Field(
        description="A Pydantic model to be used to create a JSON output.",
        default=None,
    )
    output_pydantic: Annotated[
        type[BaseModel] | None,
        BeforeValidator(_deserialize_model_class),
        PlainSerializer(
            _serialize_model_class, return_type=dict | None, when_used="json"
        ),
    ] = Field(
        description="A Pydantic model to be used to create a Pydantic output.",
        default=None,
    )
    response_model: Annotated[
        type[BaseModel] | None,
        BeforeValidator(_deserialize_model_class),
        PlainSerializer(
            _serialize_model_class, return_type=dict | None, when_used="json"
        ),
    ] = Field(
        description="A Pydantic model for structured LLM outputs using native provider features.",
        default=None,
    )
    output_file: str | None = Field(
        description="A file path to be used to create a file output.",
        default=None,
    )
    artifact: Artifact | bool | None = Field(
        description=(
            "Save the task's final output as this artifact. True names it "
            "after the task and picks the kind from the output."
        ),
        default=None,
    )
    create_directory: bool | None = Field(
        description="Whether to create the directory for output_file if it doesn't exist.",
        default=True,
    )
    output: TaskOutput | None = Field(
        description="Task output, it's final result after being executed", default=None
    )
    tools: list[BaseTool] | None = Field(
        default_factory=list,
        description="Tools the agent is limited to use for this task.",
    )
    input_files: dict[str, FileInput] = Field(
        default_factory=dict,
        description="Named input files for this task. Keys are reference names, values are paths or File objects.",
    )
    security_config: SecurityConfig = Field(
        default_factory=SecurityConfig,
        description="Security configuration for the task.",
    )
    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        frozen=True,
        description="Unique identifier for the object, not set by user.",
    )
    human_input: bool | None = Field(
        description="Whether the task should have a human review the final answer of the agent",
        default=False,
    )
    markdown: bool | None = Field(
        description="Whether the task should instruct the agent to return the final answer formatted in Markdown",
        default=False,
    )
    converter_cls: Annotated[
        type[Converter] | None,
        BeforeValidator(lambda v: v if v is None or isinstance(v, type) else None),
        PlainSerializer(
            _serialize_model_class, return_type=dict | None, when_used="json"
        ),
    ] = Field(
        description="A converter class used to export structured output",
        default=None,
    )
    processed_by_agents: set[str] = Field(default_factory=set)
    guardrail: Annotated[
        GuardrailType | None,
        PlainSerializer(
            serialize_guardrail_for_json,
            return_type=str | None,
            when_used="json",
        ),
    ] = Field(
        default=None,
        description="Function or string description of a guardrail to validate task output before proceeding to next task",
    )
    guardrails: Annotated[
        GuardrailsType | None,
        PlainSerializer(
            serialize_guardrails_for_json,
            return_type=list[str] | str | None,
            when_used="json",
        ),
    ] = Field(
        default=None,
        description="List of guardrails to validate task output before proceeding to next task. Also supports a single guardrail function or string description of a guardrail to validate task output before proceeding to next task",
    )

    max_retries: int | None = Field(
        default=None,
        description="[DEPRECATED] Maximum number of retries when guardrail fails. Use guardrail_max_retries instead. Will be removed in v1.0.0",
    )
    guardrail_max_retries: int = Field(
        default=3, description="Maximum number of retries when guardrail fails"
    )
    retry_count: int = Field(default=0, description="Current number of retries")
    tool_failure_policy: ToolFailurePolicy | None = Field(
        default=None,
        description=(
            "Overrides the agent's tool_failure_policy for this task only. "
            "None inherits."
        ),
    )
    start_time: datetime.datetime | None = Field(
        default=None, description="Start time of the task execution"
    )
    end_time: datetime.datetime | None = Field(
        default=None, description="End time of the task execution"
    )
    allow_crewai_trigger_context: bool | None = Field(
        default=None,
        description="Whether this task should append 'Trigger Payload: {crewai_trigger_payload}' to the task description when crewai_trigger_payload exists in crew inputs.",
    )
    _guardrail: GuardrailCallable | None = PrivateAttr(default=None)
    _guardrails: list[GuardrailCallable] = PrivateAttr(
        default_factory=list,
    )
    _guardrail_retry_counts: dict[int, int] = PrivateAttr(
        default_factory=dict,
    )
    _original_description: str | None = PrivateAttr(default=None)
    # The description as a caller wrote it (filled in by the inputs), without the
    # model text crewAI appends: a crew chat's history and crew or agent planning.
    # None while nothing has been appended and no inputs filled it in.
    _input_description: str | None = PrivateAttr(default=None)
    _original_expected_output: str | None = PrivateAttr(default=None)
    _original_output_file: str | None = PrivateAttr(default=None)
    _original_artifact_path: str | None = PrivateAttr(default=None)
    checkpoint_original_description: str | None = Field(default=None, exclude=False)
    checkpoint_original_expected_output: str | None = Field(default=None, exclude=False)
    checkpoint_input_description: str | None = Field(default=None, exclude=False)
    _thread: threading.Thread | None = PrivateAttr(default=None)
    # Which of the agent's models this execution runs on, kept for guardrail retries.
    _routed_to: str | None = PrivateAttr(default=None)
    model_config = {"arbitrary_types_allowed": True}

    @field_validator("guardrail")
    @classmethod
    def validate_guardrail_function(
        cls, v: str | GuardrailCallable | None
    ) -> str | GuardrailCallable | None:
        """
        If v is a callable, validate that the guardrail function has the correct signature and behavior.
        If v is a string, return it as is.

        While type hints provide static checking, this validator ensures runtime safety by:
        1. Verifying the function accepts exactly one parameter (the TaskOutput)
        2. Checking return type annotations match Tuple[bool, Any] if present
        3. Providing clear, immediate error messages for debugging

        This runtime validation is crucial because:
        - Type hints are optional and can be ignored at runtime
        - Function signatures need immediate validation before task execution
        - Clear error messages help users debug guardrail implementation issues

        Args:
            v: The guardrail function to validate or a string describing the guardrail task

        Returns:
            The validated guardrail function or a string describing the guardrail task

        Raises:
            ValueError: If the function signature is invalid or return annotation
                       doesn't match Tuple[bool, Any]
        """
        if v is not None and callable(v):
            sig = inspect.signature(v)
            positional_args = [
                param
                for param in sig.parameters.values()
                if param.default is inspect.Parameter.empty
            ]
            if len(positional_args) != 1:
                raise ValueError("Guardrail function must accept exactly one parameter")

            return_annotation = sig.return_annotation
            if return_annotation != inspect.Signature.empty:
                return_annotation_args = get_args(return_annotation)
                if not (
                    get_origin(return_annotation) is tuple
                    and len(return_annotation_args) == 2
                    and return_annotation_args[0] is bool
                    and (
                        return_annotation_args[1] is Any
                        or return_annotation_args[1] is str
                        or return_annotation_args[1] is TaskOutput
                        or return_annotation_args[1] == str | TaskOutput
                    )
                ):
                    raise ValueError(
                        "If return type is annotated, it must be Tuple[bool, Any]"
                    )
        return v

    @model_validator(mode="before")
    @classmethod
    def process_model_config(cls, values: dict[str, Any]) -> dict[str, Any]:
        return process_config(values, cls)

    @model_validator(mode="after")
    def validate_required_fields(self) -> Self:
        if self.description is None:
            raise ValueError(
                "description must be provided either directly or through config"
            )
        if self.expected_output is None:
            raise ValueError(
                "expected_output must be provided either directly or through config"
            )
        return self

    @model_validator(mode="after")
    def ensure_guardrail_is_callable(self) -> Task:
        if callable(self.guardrail):
            self._guardrail = self.guardrail
        elif isinstance(self.guardrail, str):
            from crewai.tasks.llm_guardrail import LLMGuardrail

            if self.agent is None:
                raise ValueError("Agent is required to use LLMGuardrail")

            if not isinstance(self.agent.llm, BaseLLM):
                raise ValueError(
                    "Agent must have a BaseLLM instance to use LLMGuardrail"
                )
            self._guardrail = cast(
                GuardrailCallable,
                LLMGuardrail(description=self.guardrail, llm=self.agent.llm),
            )

        return self

    @model_validator(mode="after")
    def ensure_guardrails_is_list_of_callables(self) -> Task:
        guardrails = []
        if self.guardrails is not None:
            if isinstance(self.guardrails, (list, tuple)):
                if len(self.guardrails) > 0:
                    for guardrail in self.guardrails:
                        if callable(guardrail):
                            guardrails.append(guardrail)
                        elif isinstance(guardrail, str):
                            if self.agent is None:
                                raise ValueError(
                                    "Agent is required to use non-programmatic guardrails"
                                )
                            from crewai.tasks.llm_guardrail import LLMGuardrail

                            if not isinstance(self.agent.llm, BaseLLM):
                                raise ValueError(
                                    "Agent must have a BaseLLM instance to use LLMGuardrail"
                                )
                            guardrails.append(
                                cast(
                                    GuardrailCallable,
                                    LLMGuardrail(
                                        description=guardrail, llm=self.agent.llm
                                    ),
                                )
                            )
                        else:
                            raise ValueError("Guardrail must be a callable or a string")
            else:
                if callable(self.guardrails):
                    guardrails.append(self.guardrails)
                elif isinstance(self.guardrails, str):
                    if self.agent is None:
                        raise ValueError(
                            "Agent is required to use non-programmatic guardrails"
                        )
                    from crewai.tasks.llm_guardrail import LLMGuardrail

                    if not isinstance(self.agent.llm, BaseLLM):
                        raise ValueError(
                            "Agent must have a BaseLLM instance to use LLMGuardrail"
                        )
                    guardrails.append(
                        cast(
                            GuardrailCallable,
                            LLMGuardrail(
                                description=self.guardrails, llm=self.agent.llm
                            ),
                        )
                    )
                else:
                    raise ValueError("Guardrail must be a callable or a string")

        self._guardrails = guardrails
        if self._guardrails:
            self.guardrail = None
            self._guardrail = None

        return self

    @field_validator("id", mode="before")
    @classmethod
    def _deny_user_set_id(cls, v: UUID4 | None, info: Any) -> UUID4 | None:
        if v and not (info.context or {}).get("from_checkpoint"):
            raise PydanticCustomError(
                "may_not_set_field", "This field is not to be set by the user.", {}
            )
        return v

    @field_validator("input_files", mode="before")
    @classmethod
    def _normalize_input_files(cls, v: dict[str, Any]) -> dict[str, Any]:
        """Convert string paths to FilePath objects."""
        if not v:
            return v

        if not HAS_CREWAI_FILES:
            return v

        result = {}
        for key, value in v.items():
            if isinstance(value, str):
                result[key] = FilePath(path=Path(value))
            else:
                result[key] = value
        return result

    @staticmethod
    def _validate_output_file_path(
        value: str, *, allow_templates: bool = False, label: str = "output_file"
    ) -> str:
        """Validate an output file path for security concerns.

        Args:
            value: The output file path to validate.
            allow_templates: If True, permit ``{var}`` template placeholders and
                preserve leading slashes for template paths.  When False (the
                default), template syntax is rejected and the path is returned
                unchanged — this is the mode used after interpolation, where
                the caller decides whether an absolute result is allowed.

        Returns:
            The validated (and potentially modified) path string.

        Raises:
            ValueError: If the path contains path traversal sequences, shell
                expansion characters, shell special characters, or (when
                *allow_templates* is ``False``) unresolved template variables.
        """
        if _has_parent_segment(value):
            raise ValueError(
                f"Path traversal attempts are not allowed in {label} paths"
            )

        if value.startswith(("~", "$")):
            raise ValueError(
                f"Shell expansion characters are not allowed in {label} paths"
            )

        if any(char in value for char in ["|", ">", "<", "&", ";"]):
            raise ValueError(
                f"Shell special characters are not allowed in {label} paths"
            )

        if "{" in value or "}" in value:
            if not allow_templates:
                raise ValueError(
                    f"Unresolved template variables are not allowed in interpolated {label} paths"
                )
            template_vars = [part.split("}")[0] for part in value.split("{")[1:]]
            for var in template_vars:
                if not var.isidentifier():
                    raise ValueError(f"Invalid template variable name: {var}")
            return value

        if allow_templates and value.startswith("/"):
            return value[1:]
        return value

    @field_validator("artifact")
    @classmethod
    def artifact_kind_validation(
        cls, value: Artifact | bool | None
    ) -> Artifact | bool | None:
        """Reject kinds a task's text output can never fill."""
        if isinstance(value, Artifact):
            if value.file_path is not None:
                cls._validate_output_file_path(
                    value.file_path, allow_templates=True, label="artifact.file_path"
                )
            return check_artifact_source(value)
        return value or None

    @field_validator("output_file")
    @classmethod
    def output_file_validation(cls, value: str | None) -> str | None:
        """Validate the output file path.

        Args:
            value: The output file path to validate. Can be None or a string.
                  If the path contains template variables (e.g. {var}), leading slashes are preserved.
                  For regular paths, leading slashes are stripped.

        Returns:
            The validated and potentially modified path, or None if no path was provided.

        Raises:
            ValueError: If the path contains invalid characters, path traversal attempts,
                      or other security concerns.
        """
        if value is None:
            return None
        return cls._validate_output_file_path(value, allow_templates=True)

    @model_validator(mode="after")
    def set_attributes_based_on_config(self) -> Task:
        """Set attributes based on the agent configuration."""
        if self.config:
            for key, value in self.config.items():
                setattr(self, key, value)
        return self

    @model_validator(mode="after")
    def check_tools(self) -> Self:
        """Check if the tools are set."""
        if not self.tools and self.agent and self.agent.tools:
            self.tools = self.agent.tools
        return self

    @model_validator(mode="after")
    def check_output(self) -> Self:
        """Check if an output type is set."""
        output_types = [self.output_json, self.output_pydantic]
        if len([type for type in output_types if type]) > 1:
            raise PydanticCustomError(
                "output_type",
                "Only one output type can be set, either output_pydantic or output_json.",
                {},
            )
        return self

    @model_validator(mode="after")
    def handle_max_retries_deprecation(self) -> Self:
        if self.max_retries is not None:
            warnings.warn(
                "The 'max_retries' parameter is deprecated and will be removed in CrewAI v1.0.0. "
                "Please use 'guardrail_max_retries' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            self.guardrail_max_retries = self.max_retries
        return self

    def execute_sync(
        self,
        agent: BaseAgent | None = None,
        context: str | None = None,
        tools: list[BaseTool] | None = None,
    ) -> TaskOutput:
        """Execute the task synchronously."""
        self.start_time = datetime.datetime.now()
        return self._execute_core(agent, context, tools)

    @property
    def key(self) -> str:
        description = self._original_description or self.description
        expected_output = self._original_expected_output or self.expected_output
        source = [description, expected_output]

        return md5("|".join(source).encode(), usedforsecurity=False).hexdigest()

    @property
    def execution_duration(self) -> float | None:
        if not self.start_time or not self.end_time:
            return None
        return (self.end_time - self.start_time).total_seconds()

    def execute_async(
        self,
        agent: BaseAgent | None = None,
        context: str | None = None,
        tools: list[BaseTool] | None = None,
    ) -> Future[TaskOutput]:
        """Execute the task asynchronously."""
        future: Future[TaskOutput] = Future()
        ctx = contextvars.copy_context()
        threading.Thread(
            daemon=True,
            target=ctx.run,
            args=(self._execute_task_async, agent, context, tools, future),
        ).start()
        return future

    def _execute_task_async(
        self,
        agent: BaseAgent | None,
        context: str | None,
        tools: list[Any] | None,
        future: Future[TaskOutput],
    ) -> None:
        """Execute the task asynchronously with context handling."""
        try:
            self.start_time = datetime.datetime.now()
            result = self._execute_core(agent, context, tools)
            future.set_result(result)
        except Exception as e:
            future.set_exception(e)

    async def aexecute_sync(
        self,
        agent: BaseAgent | None = None,
        context: str | None = None,
        tools: list[BaseTool] | None = None,
    ) -> TaskOutput:
        """Execute the task asynchronously using native async/await."""
        self.start_time = datetime.datetime.now()
        return await self._aexecute_core(agent, context, tools)

    async def _aexecute_core(
        self,
        agent: BaseAgent | None,
        context: str | None,
        tools: list[Any] | None,
    ) -> TaskOutput:
        """Run the core execution logic of the task asynchronously."""
        task_id_token = set_current_task_id(str(self.id))
        self._store_input_files()
        try:
            agent = agent or self.agent
            self.agent = agent
            if not agent:
                raise Exception(
                    f"The task '{self.description}' has no agent assigned, therefore it can't be executed directly and should be executed in a Crew using a specific process that support that, like hierarchical."
                )

            self.prompt_context = context
            self._routed_to = None
            tools = tools or self.tools or []

            self.processed_by_agents.add(agent.role)
            executor = agent.agent_executor
            if not (
                executor and executor._resuming and resume_task_scope(str(self.id))
            ):
                crewai_event_bus.emit(
                    self, TaskStartedEvent(context=context, task=self)
                )

            from crewai.hooks.contexts import StepContext
            from crewai.hooks.dispatch import InterceptionPoint, dispatch

            pre_step_ctx = StepContext(
                kind="task",
                step_name=self.name or self.description,
                agent=agent,
                agent_role=getattr(agent, "role", None),
                task=self,
                payload=context,
            )
            dispatch(InterceptionPoint.PRE_STEP, pre_step_ctx)
            context = pre_step_ctx.payload

            with (
                tool_failure_collector() as execution_failures,
                run_messages(self) as conversations,
            ):
                result = await agent.aexecute_task(
                    task=self,
                    context=context,
                    tools=tools,
                )

            self._post_agent_execution(agent)

            if isinstance(result, BaseModel):
                raw = result.model_dump_json()
                if self.output_pydantic:
                    pydantic_output = result
                    json_output = None
                elif self.output_json:
                    pydantic_output = None
                    json_output = result.model_dump(mode="json")
                else:
                    pydantic_output = None
                    json_output = None
            elif not self._guardrails and not self._guardrail:
                raw = result
                pydantic_output, json_output = await self._aexport_output(result)
            else:
                raw = result
                pydantic_output, json_output = self._export_output_locally(result)

            task_output = TaskOutput(
                name=self.name or self.description,
                description=self.description,
                expected_output=self.expected_output,
                raw=raw,
                pydantic=pydantic_output,
                json_dict=json_output,
                agent=agent.role,
                output_format=self._get_output_format(),
                messages=conversations[-1] if conversations else agent.last_messages,  # type: ignore[attr-defined]
                tool_failures=list(execution_failures),
            )

            if self._guardrails:
                for idx, guardrail in enumerate(self._guardrails):
                    task_output = await self._ainvoke_guardrail_function(
                        task_output=task_output,
                        agent=agent,
                        tools=tools,
                        guardrail=guardrail,
                        guardrail_index=idx,
                    )

            if self._guardrail:
                task_output = await self._ainvoke_guardrail_function(
                    task_output=task_output,
                    agent=agent,
                    tools=tools,
                    guardrail=self._guardrail,
                )

            post_step_ctx = StepContext(
                kind="task",
                step_name=self.name or self.description,
                agent=agent,
                agent_role=getattr(agent, "role", None),
                task=self,
                output=task_output,
                payload=task_output,
            )
            dispatch(InterceptionPoint.POST_STEP, post_step_ctx)
            task_output = cast(TaskOutput, post_step_ctx.payload)

            self.output = task_output
            self.end_time = datetime.datetime.now()
            if self.output_file:
                self._save_file(self._output_content(task_output))
            if self.artifact:
                task_output.artifact = await asyncio.to_thread(
                    self._save_artifact, self.artifact, task_output
                )

            if self.callback:
                cb_result = self.callback(self.output)
                if inspect.isawaitable(cb_result):
                    await cb_result

            crew = self.agent.crew  # type: ignore[union-attr]
            if (
                crew
                and not isinstance(crew, str)
                and crew.task_callback
                and crew.task_callback != self.callback
            ):
                cb_result = crew.task_callback(self.output)
                if inspect.isawaitable(cb_result):
                    await cb_result

            crewai_event_bus.emit(
                self,
                TaskCompletedEvent(output=task_output, task=self),
            )
            return task_output
        except Exception as e:
            self.end_time = datetime.datetime.now()
            crewai_event_bus.emit(
                self,
                TaskFailedEvent(error=str(e), error_type=type(e), task=self),
            )
            raise e
        finally:
            clear_task_files(self.id)
            reset_current_task_id(task_id_token)

    def _execute_core(
        self,
        agent: BaseAgent | None,
        context: str | None,
        tools: list[Any] | None,
    ) -> TaskOutput:
        """Run the core execution logic of the task."""
        task_id_token = set_current_task_id(str(self.id))
        self._store_input_files()
        try:
            agent = agent or self.agent
            self.agent = agent
            if not agent:
                raise Exception(
                    f"The task '{self.description}' has no agent assigned, therefore it can't be executed directly and should be executed in a Crew using a specific process that support that, like hierarchical."
                )

            self.prompt_context = context
            self._routed_to = None
            tools = tools or self.tools or []

            self.processed_by_agents.add(agent.role)
            executor = agent.agent_executor
            if not (
                executor and executor._resuming and resume_task_scope(str(self.id))
            ):
                crewai_event_bus.emit(
                    self, TaskStartedEvent(context=context, task=self)
                )

            from crewai.hooks.contexts import StepContext
            from crewai.hooks.dispatch import InterceptionPoint, dispatch

            pre_step_ctx = StepContext(
                kind="task",
                step_name=self.name or self.description,
                agent=agent,
                agent_role=getattr(agent, "role", None),
                task=self,
                payload=context,
            )
            dispatch(InterceptionPoint.PRE_STEP, pre_step_ctx)
            context = pre_step_ctx.payload

            with (
                tool_failure_collector() as execution_failures,
                run_messages(self) as conversations,
            ):
                result = agent.execute_task(
                    task=self,
                    context=context,
                    tools=tools,
                )

            self._post_agent_execution(agent)

            if isinstance(result, BaseModel):
                raw = result.model_dump_json()
                if self.output_pydantic:
                    pydantic_output = result
                    json_output = None
                elif self.output_json:
                    pydantic_output = None
                    json_output = result.model_dump(mode="json")
                else:
                    pydantic_output = None
                    json_output = None
            elif not self._guardrails and not self._guardrail:
                raw = result
                pydantic_output, json_output = self._export_output(result)
            else:
                raw = result
                pydantic_output, json_output = self._export_output_locally(result)

            task_output = TaskOutput(
                name=self.name or self.description,
                description=self.description,
                expected_output=self.expected_output,
                raw=raw,
                pydantic=pydantic_output,
                json_dict=json_output,
                agent=agent.role,
                output_format=self._get_output_format(),
                messages=conversations[-1] if conversations else agent.last_messages,  # type: ignore[attr-defined]
                tool_failures=list(execution_failures),
            )

            if self._guardrails:
                for idx, guardrail in enumerate(self._guardrails):
                    task_output = self._invoke_guardrail_function(
                        task_output=task_output,
                        agent=agent,
                        tools=tools,
                        guardrail=guardrail,
                        guardrail_index=idx,
                    )

            if self._guardrail:
                task_output = self._invoke_guardrail_function(
                    task_output=task_output,
                    agent=agent,
                    tools=tools,
                    guardrail=self._guardrail,
                )

            post_step_ctx = StepContext(
                kind="task",
                step_name=self.name or self.description,
                agent=agent,
                agent_role=getattr(agent, "role", None),
                task=self,
                output=task_output,
                payload=task_output,
            )
            dispatch(InterceptionPoint.POST_STEP, post_step_ctx)
            task_output = cast(TaskOutput, post_step_ctx.payload)

            self.output = task_output
            self.end_time = datetime.datetime.now()
            if self.output_file:
                self._save_file(self._output_content(task_output))
            if self.artifact:
                task_output.artifact = self._save_artifact(self.artifact, task_output)

            if self.callback:
                cb_result = self.callback(self.output)
                if inspect.iscoroutine(cb_result):
                    asyncio.run(cb_result)

            crew = self.agent.crew  # type: ignore[union-attr]
            if (
                crew
                and not isinstance(crew, str)
                and crew.task_callback
                and crew.task_callback != self.callback
            ):
                cb_result = crew.task_callback(self.output)
                if inspect.iscoroutine(cb_result):
                    asyncio.run(cb_result)

            crewai_event_bus.emit(
                self,
                TaskCompletedEvent(output=task_output, task=self),
            )
            return task_output
        except Exception as e:
            self.end_time = datetime.datetime.now()
            crewai_event_bus.emit(
                self,
                TaskFailedEvent(error=str(e), error_type=type(e), task=self),
            )
            raise e
        finally:
            clear_task_files(self.id)
            reset_current_task_id(task_id_token)

    def _post_agent_execution(self, agent: BaseAgent) -> None:
        pass

    def prompt(self) -> str:
        """Generates the task prompt with optional markdown formatting.

        When the markdown attribute is True, instructions for formatting the
        response in Markdown syntax will be added to the prompt.

        Returns:
            str: The formatted prompt string containing the task description,
                 expected output, and optional markdown formatting instructions.
        """
        description = self.description

        should_inject = self.allow_crewai_trigger_context

        if should_inject and self.agent:
            crew = self.agent.crew
            if crew and not isinstance(crew, str) and crew._inputs:
                trigger_payload = crew._inputs.get("crewai_trigger_payload")
                if trigger_payload is not None:
                    description += f"\n\nTrigger Payload: {trigger_payload}"

        if self.agent and self.agent.crew and not isinstance(self.agent.crew, str):
            files = get_all_files(self.agent.crew.id, self.id)
            if files:
                listing = describe_input_files(
                    *split_files_for_llm(self.agent.llm, files)
                )
                if listing:
                    description += "\n\n" + listing

        tasks_slices = [description]

        output = I18N_DEFAULT.slice("expected_output").format(
            expected_output=self.expected_output
        )
        tasks_slices = [description, output]

        if self.markdown:
            markdown_instruction = """Your final answer MUST be formatted in Markdown syntax.
Follow these guidelines:
- Use # for headers
- Use ** for bold text
- Use * for italic text
- Use - or * for bullet points
- Use `code` for inline code
- Use ```language for code blocks"""
            tasks_slices.append(markdown_instruction)
        return "\n".join(tasks_slices)

    def _interpolate_path(
        self,
        template: str,
        inputs: dict[str, str | int | float | dict[str, Any] | list[Any]],
        label: str,
    ) -> str:
        """Fill ``{placeholders}`` in a file path template and re-validate it."""
        try:
            path = interpolate_only(input_string=template, inputs=inputs)
        except (KeyError, ValueError) as e:
            raise ValueError(f"Error interpolating {label} path: {e!s}") from e

        return validate_interpolated_path(path, template, label)

    def interpolate_inputs_and_add_conversation_history(
        self, inputs: dict[str, str | int | float | dict[str, Any] | list[Any]]
    ) -> None:
        """Interpolate inputs into the task description, expected output, and output file path.
           Add conversation history if present.

        Args:
            inputs: Dictionary mapping template variables to their values.
                   Supported value types are strings, integers, and floats.

        Raises:
            ValueError: If a required template variable is missing from inputs.
        """
        if self._original_description is None:
            # Without the plan a run before this one appended.
            self._original_description = self._input_description or self.description
        if self._original_expected_output is None:
            self._original_expected_output = self.expected_output
        if self.output_file is not None and self._original_output_file is None:
            self._original_output_file = self.output_file
        if (
            isinstance(self.artifact, Artifact)
            and self.artifact.file_path is not None
            and self._original_artifact_path is None
        ):
            self._original_artifact_path = self.artifact.file_path

        if not inputs:
            # The description stays as the last inputs filled it in, and so
            # does the text of it a caller wrote.
            self._record_input_description()
            return

        try:
            self.description = interpolate_only(
                input_string=self._original_description, inputs=inputs
            )
        except KeyError as e:
            raise ValueError(
                f"Missing required template variable '{e.args[0]}' in description"
            ) from e
        except ValueError as e:
            raise ValueError(f"Error interpolating description: {e!s}") from e

        self.description = process_content(self.description, {"task": self})
        # "" marks a task restored from a checkpoint that didn't record its
        # caller's text (before 1.15.38), so its description may hold a plan: it
        # stays unknown, and no spreadsheet URL is read from it.
        if self._input_description != "":
            self._input_description = self.description
        self._original_expected_output = process_content(
            self._original_expected_output, {"task": self}
        )

        try:
            self.expected_output = interpolate_only(
                input_string=self._original_expected_output, inputs=inputs
            )
        except (KeyError, ValueError) as e:
            raise ValueError(f"Error interpolating expected_output: {e!s}") from e

        if self.output_file is not None:
            self.output_file = self._interpolate_path(
                cast(str, self._original_output_file), inputs, "output_file"
            )
        if isinstance(self.artifact, Artifact) and self._original_artifact_path:
            self.artifact = self.artifact.model_copy(
                update={
                    "file_path": self._interpolate_path(
                        self._original_artifact_path, inputs, "artifact.file_path"
                    )
                }
            )

        if inputs.get("crew_chat_messages"):
            conversation_instruction = I18N_DEFAULT.slice(
                "conversation_history_instruction"
            )

            crew_chat_messages_json = str(inputs["crew_chat_messages"])

            try:
                crew_chat_messages = json.loads(crew_chat_messages_json)
            except json.JSONDecodeError as e:
                if self.agent and self.agent.verbose:
                    PRINTER.print(
                        f"An error occurred while parsing crew chat messages: {e}",
                        color="red",
                    )
                raise

            conversation_history = "\n".join(
                f"{msg['role'].capitalize()}: {msg['content']}"
                for msg in crew_chat_messages
                if isinstance(msg, dict) and "role" in msg and "content" in msg
            )

            self.description += (
                f"\n\n{conversation_instruction}\n\n{conversation_history}"
            )

    def _record_input_description(self) -> None:
        """Keep the description as the caller wrote it, before crewAI adds text a
        caller didn't write: the agent reads spreadsheet URLs from this text only."""
        if self._input_description is None:
            self._input_description = self.description

    def _append_model_text(self, text: str) -> None:
        """Add a plan, which is model text, to the description."""
        self._record_input_description()
        self.description += text

    def increment_tools_errors(self) -> None:
        """Increment the tools errors counter."""
        self.tools_errors += 1

    def increment_delegations(self, agent_name: str | None) -> None:
        """Increment the delegations counter."""
        if agent_name:
            self.processed_by_agents.add(agent_name)
        self.delegations += 1

    def copy(  # type: ignore
        self, agents: Sequence[BaseAgent], task_mapping: dict[str, Task]
    ) -> Task:
        """Creates a deep copy of the Task while preserving its original class type.

        Args:
            agents: List of agents available for the task.
            task_mapping: Dictionary mapping task IDs to Task instances.

        Returns:
            A copy of the task with the same class type as the original.
        """
        exclude = {
            "id",
            "agent",
            "context",
            "tools",
            # Run artifacts of the run this task already had; a copy is
            # built for a fresh execution, and a carried output would
            # make a checkpointed crew's copy skip the task entirely.
            "output",
            "checkpoint_original_description",
            "checkpoint_original_expected_output",
            "checkpoint_input_description",
        }

        copied_data = self.model_dump(exclude=exclude)
        copied_data = {k: v for k, v in copied_data.items() if v is not None}

        cloned_context = (
            self.context
            if self.context is NOT_SPECIFIED
            else [task_mapping[context_task.key] for context_task in self.context]
            if isinstance(self.context, list)
            else None
        )

        def get_agent_by_role(role: str) -> BaseAgent | None:
            return next((agent for agent in agents if agent.role == role), None)

        cloned_agent = get_agent_by_role(self.agent.role) if self.agent else None
        cloned_tools = shallow_copy(self.tools) if self.tools else []

        copied = self.__class__(
            **copied_data,
            context=cloned_context,
            agent=cloned_agent,
            tools=cloned_tools,
        )
        copied._input_description = self._input_description
        return copied

    def _export_output(
        self, result: str | BaseModel
    ) -> tuple[BaseModel | None, dict[str, Any] | None]:
        pydantic_output: BaseModel | None = None
        json_output: dict[str, Any] | None = None

        if model := self.output_pydantic or self.output_json:
            model_output = convert_to_model(
                result,
                self.output_pydantic,
                self.output_json,
                self.agent,
                self.converter_cls,
            )
            pydantic_output, json_output = self._unpack_model_output(
                model_output, model, is_json_output=self.output_json is not None
            )

        return pydantic_output, json_output

    async def _aexport_output(
        self, result: str | BaseModel
    ) -> tuple[BaseModel | None, dict[str, Any] | None]:
        """Async equivalent of ``_export_output`` — uses ``acall`` so the event loop is not blocked."""
        pydantic_output: BaseModel | None = None
        json_output: dict[str, Any] | None = None

        if model := self.output_pydantic or self.output_json:
            model_output = await async_convert_to_model(
                result,
                self.output_pydantic,
                self.output_json,
                self.agent,
                self.converter_cls,
            )
            pydantic_output, json_output = self._unpack_model_output(
                model_output, model, is_json_output=self.output_json is not None
            )

        return pydantic_output, json_output

    def _export_output_locally(
        self, result: str | BaseModel
    ) -> tuple[BaseModel | None, dict[str, Any] | None]:
        """Validate structured output locally without invoking any LLM converter."""
        model = self.output_pydantic or self.output_json
        if not model:
            return None, None

        is_json_output = self.output_json is not None
        if isinstance(result, BaseModel):
            if isinstance(result, model):
                return (
                    (None, result.model_dump(mode="json"))
                    if is_json_output
                    else (result, None)
                )
            result = result.model_dump_json()

        if not isinstance(result, str):
            return None, None

        try:
            escaped_result = json.dumps(json.loads(result, strict=False))
            model_output = validate_model(
                result=escaped_result, model=model, is_json_output=is_json_output
            )
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
            return None, None

        return self._unpack_model_output(
            model_output, model, is_json_output=is_json_output
        )

    def _reconcile_guardrail_output(
        self,
        task_output: TaskOutput,
        *,
        pre_raw: str,
        pre_pydantic: BaseModel | None,
        pre_pydantic_snapshot: BaseModel | None,
        pre_json_dict: dict[str, Any] | None,
        pre_json_snapshot: dict[str, Any] | None,
    ) -> bool:
        """Keep guardrail-modified structured fields; refresh stale ones locally if raw changed.

        Returns True when the guardrail explicitly changed structured fields or
        when raw changed and fields were reconciled locally (no LLM export needed).
        """
        if not (self.output_pydantic or self.output_json):
            return False

        pydantic_changed = (
            task_output.pydantic is not pre_pydantic
            or task_output.pydantic != pre_pydantic_snapshot
        )
        json_changed = (
            task_output.json_dict is not pre_json_dict
            or task_output.json_dict != pre_json_snapshot
        )
        if pydantic_changed or json_changed:
            return True

        if task_output.raw != pre_raw:
            pydantic_output, json_output = self._export_output_locally(task_output.raw)
            task_output.pydantic = pydantic_output
            task_output.json_dict = json_output
            return True

        return False

    def _snapshot_structured_output(
        self, task_output: TaskOutput
    ) -> tuple[
        str,
        BaseModel | None,
        BaseModel | None,
        dict[str, Any] | None,
        dict[str, Any] | None,
    ]:
        pre_pydantic = task_output.pydantic
        pre_pydantic_snapshot = (
            pre_pydantic.model_copy(deep=True)
            if isinstance(pre_pydantic, BaseModel)
            else pre_pydantic
        )
        pre_json_dict = task_output.json_dict
        pre_json_snapshot = (
            deepcopy(pre_json_dict) if pre_json_dict is not None else None
        )
        return (
            task_output.raw,
            pre_pydantic,
            pre_pydantic_snapshot,
            pre_json_dict,
            pre_json_snapshot,
        )

    @staticmethod
    def _unpack_model_output(
        model_output: dict[str, Any] | BaseModel | str,
        model: type[BaseModel],
        *,
        is_json_output: bool,
    ) -> tuple[BaseModel | None, dict[str, Any] | None]:
        # A string is either JSON a converter produced or the original answer
        # that conversion fell back to; keep the validated result when it fits.
        if isinstance(model_output, str):
            try:
                model_output = validate_model(model_output, model, is_json_output)
            except ValidationError:
                return None, None
        if isinstance(model_output, BaseModel):
            return model_output, None
        if isinstance(model_output, dict):
            return None, model_output
        return None, None

    def _get_output_format(self) -> OutputFormat:
        if self.output_json:
            return OutputFormat.JSON
        if self.output_pydantic:
            return OutputFormat.PYDANTIC
        return OutputFormat.RAW

    @staticmethod
    def _output_content(task_output: TaskOutput) -> dict[str, Any] | str:
        if task_output.json_dict:
            return task_output.json_dict
        if task_output.pydantic:
            return task_output.pydantic.model_dump_json()
        return task_output.raw

    def _save_artifact(
        self, artifact: Artifact | bool, task_output: TaskOutput
    ) -> SavedArtifact | None:
        """Save the output as ``artifact``. Logs and returns None if it fails."""
        content = self._output_content(task_output)
        if isinstance(content, dict):
            content = json.dumps(content, ensure_ascii=False, indent=2)
        try:
            return save_output_artifact(
                artifact,
                content=content,
                name=self.name or self.description,
                from_task=self,
            )
        except Exception as e:
            self.logger.warning("Failed to save artifact for task %s: %s", self.id, e)
            return None

    def _save_file(self, result: dict[str, Any] | str | Any) -> None:
        """Save task output to a file.

        Note:
            For cross-platform file writing, especially on Windows, consider using FileWriterTool
            from the crewai_tools package:
                pip install 'crewai[tools]'
                from crewai_tools import FileWriterTool

        Args:
            result: The result to save to the file. Can be a dict or any stringifiable object.

        Raises:
            ValueError: If output_file is not set
            RuntimeError: If there is an error writing to the file. For cross-platform
                compatibility, especially on Windows, use FileWriterTool from crewai_tools
                package.
        """
        if self.output_file is None:
            raise ValueError("output_file is not set.")

        filewriter_recommendation = (
            "For cross-platform file writing, especially on Windows, "
            "use FileWriterTool from crewai_tools package."
        )

        try:
            resolved_path = Path(self.output_file).expanduser().resolve()
            directory = resolved_path.parent

            if self.create_directory and not directory.exists():
                directory.mkdir(parents=True, exist_ok=True)
            elif not self.create_directory and not directory.exists():
                raise RuntimeError(
                    f"Directory {directory} does not exist and create_directory is False"
                )

            with resolved_path.open("w", encoding="utf-8") as file:
                if isinstance(result, dict):
                    import json

                    json.dump(result, file, ensure_ascii=False, indent=2)
                else:
                    file.write(str(result))
        except (OSError, IOError) as e:
            raise RuntimeError(
                "\n".join(
                    [f"Failed to save output file: {e}", filewriter_recommendation]
                )
            ) from e
        return

    def _store_input_files(self) -> None:
        """Store task input files in the file store."""
        if not HAS_CREWAI_FILES or not self.input_files:
            return

        store_task_files(self.id, self.input_files)

    def __repr__(self) -> str:
        return f"Task(description={self.description}, expected_output={self.expected_output})"

    @property
    def fingerprint(self) -> Fingerprint:
        """Get the fingerprint of the task.

        Returns:
            Fingerprint: The fingerprint of the task
        """
        return self.security_config.fingerprint

    def _apply_guardrail_result(
        self,
        task_output: TaskOutput,
        result: Any,
        accumulated_failures: list[ToolFailureRecord],
    ) -> tuple[TaskOutput, str | BaseModel | None]:
        """Apply a passing guardrail's result to the task output.

        Returns the output to keep and, when the structured fields need to be
        rebuilt, the value to export them from.
        """
        if isinstance(result, TaskOutput):
            # A guardrail may return a whole new output; carry the
            # accumulated failures over or earlier attempts vanish.
            result.tool_failures = merge_tool_failures(
                accumulated_failures, result.tool_failures
            )
            # Outputs are left unexported while guardrails run, so one passed
            # straight through may still lack the configured structured field.
            needs_export = (self.output_pydantic and result.pydantic is None) or (
                self.output_json and result.json_dict is None
            )
            return result, result.raw if needs_export else None
        if isinstance(result, BaseModel):
            task_output.raw = result.model_dump_json()
            return task_output, result
        if isinstance(result, dict):
            task_output.raw = json.dumps(result, default=str)
            return task_output, task_output.raw
        if isinstance(result, str):
            task_output.raw = result
            return task_output, result
        return task_output, None

    def _invoke_guardrail_function(
        self,
        task_output: TaskOutput,
        agent: BaseAgent,
        tools: list[BaseTool],
        guardrail: GuardrailCallable | None,
        guardrail_index: int | None = None,
    ) -> TaskOutput:
        if not guardrail:
            return task_output

        if guardrail_index is not None:
            current_retry_count = self._guardrail_retry_counts.get(guardrail_index, 0)
        else:
            current_retry_count = self.retry_count

        max_attempts = self.guardrail_max_retries + 1

        # Each retry resets the agent's failure list, so accumulate to keep
        # failures from blocked attempts on the final output.
        accumulated_failures: list[ToolFailureRecord] = list(task_output.tool_failures)

        for attempt in range(max_attempts):
            (
                pre_raw,
                pre_pydantic,
                pre_pydantic_snapshot,
                pre_json_dict,
                pre_json_snapshot,
            ) = self._snapshot_structured_output(task_output)
            guardrail_result = process_guardrail(
                output=task_output,
                guardrail=guardrail,
                retry_count=current_retry_count,
                event_source=self,
                from_task=self,
                from_agent=agent,
            )

            if guardrail_result.success:
                if guardrail_result.result is None:
                    raise Exception(
                        "Task guardrail returned None as result. This is not allowed."
                    )

                task_output, to_export = self._apply_guardrail_result(
                    task_output, guardrail_result.result, accumulated_failures
                )
                if isinstance(guardrail_result.result, TaskOutput):
                    reconciled = self._reconcile_guardrail_output(
                        task_output,
                        pre_raw=pre_raw,
                        pre_pydantic=pre_pydantic,
                        pre_pydantic_snapshot=pre_pydantic_snapshot,
                        pre_json_dict=pre_json_dict,
                        pre_json_snapshot=pre_json_snapshot,
                    )
                    if reconciled:
                        to_export = None
                if to_export is not None:
                    pydantic_output, json_output = self._export_output(to_export)
                    task_output.pydantic = pydantic_output
                    task_output.json_dict = json_output

                return task_output

            if attempt >= self.guardrail_max_retries:
                guardrail_name = (
                    f"guardrail {guardrail_index}"
                    if guardrail_index is not None
                    else "guardrail"
                )
                raise Exception(
                    f"Task failed {guardrail_name} validation after {self.guardrail_max_retries} retries. "
                    f"Last error: {guardrail_result.error}"
                )

            if guardrail_index is not None:
                current_retry_count += 1
                self._guardrail_retry_counts[guardrail_index] = current_retry_count
            else:
                self.retry_count += 1
                current_retry_count = self.retry_count

            context = I18N_DEFAULT.errors("validation_error").format(
                guardrail_result_error=guardrail_result.error,
                task_output=task_output.raw,
            )
            if agent and agent.verbose:
                PRINTER.print(
                    content=f"Guardrail {guardrail_index if guardrail_index is not None else ''} blocked (attempt {attempt + 1}/{max_attempts}), retrying due to: {guardrail_result.error}\n",
                    color="yellow",
                )
            with (
                tool_failure_collector() as retry_failures,
                run_messages(self) as conversations,
            ):
                result = agent.execute_task(
                    task=self,
                    context=context,
                    tools=tools,
                )

            if isinstance(result, BaseModel):
                raw = result.model_dump_json()
                if self.output_pydantic:
                    pydantic_output = result
                    json_output = None
                elif self.output_json:
                    pydantic_output = None
                    json_output = result.model_dump(mode="json")
                else:
                    pydantic_output = None
                    json_output = None
            else:
                raw = result
                pydantic_output, json_output = self._export_output_locally(result)

            task_output = TaskOutput(
                name=self.name or self.description,
                description=self.description,
                expected_output=self.expected_output,
                raw=raw,
                pydantic=pydantic_output,
                json_dict=json_output,
                agent=agent.role,
                output_format=self._get_output_format(),
                messages=conversations[-1] if conversations else agent.last_messages,  # type: ignore[attr-defined]
                tool_failures=merge_tool_failures(accumulated_failures, retry_failures),
            )
            accumulated_failures = list(task_output.tool_failures)

        return task_output

    async def _ainvoke_guardrail_function(
        self,
        task_output: TaskOutput,
        agent: BaseAgent,
        tools: list[BaseTool],
        guardrail: GuardrailCallable | None,
        guardrail_index: int | None = None,
    ) -> TaskOutput:
        """Invoke the guardrail function asynchronously."""
        if not guardrail:
            return task_output

        if guardrail_index is not None:
            current_retry_count = self._guardrail_retry_counts.get(guardrail_index, 0)
        else:
            current_retry_count = self.retry_count

        max_attempts = self.guardrail_max_retries + 1

        # Each retry resets the agent's failure list, so accumulate to keep
        # failures from blocked attempts on the final output.
        accumulated_failures: list[ToolFailureRecord] = list(task_output.tool_failures)

        for attempt in range(max_attempts):
            (
                pre_raw,
                pre_pydantic,
                pre_pydantic_snapshot,
                pre_json_dict,
                pre_json_snapshot,
            ) = self._snapshot_structured_output(task_output)
            guardrail_result = process_guardrail(
                output=task_output,
                guardrail=guardrail,
                retry_count=current_retry_count,
                event_source=self,
                from_task=self,
                from_agent=agent,
            )

            if guardrail_result.success:
                if guardrail_result.result is None:
                    raise Exception(
                        "Task guardrail returned None as result. This is not allowed."
                    )

                task_output, to_export = self._apply_guardrail_result(
                    task_output, guardrail_result.result, accumulated_failures
                )
                if isinstance(guardrail_result.result, TaskOutput):
                    reconciled = self._reconcile_guardrail_output(
                        task_output,
                        pre_raw=pre_raw,
                        pre_pydantic=pre_pydantic,
                        pre_pydantic_snapshot=pre_pydantic_snapshot,
                        pre_json_dict=pre_json_dict,
                        pre_json_snapshot=pre_json_snapshot,
                    )
                    if reconciled:
                        to_export = None
                if to_export is not None:
                    pydantic_output, json_output = await self._aexport_output(to_export)
                    task_output.pydantic = pydantic_output
                    task_output.json_dict = json_output

                return task_output

            if attempt >= self.guardrail_max_retries:
                guardrail_name = (
                    f"guardrail {guardrail_index}"
                    if guardrail_index is not None
                    else "guardrail"
                )
                raise Exception(
                    f"Task failed {guardrail_name} validation after {self.guardrail_max_retries} retries. "
                    f"Last error: {guardrail_result.error}"
                )

            if guardrail_index is not None:
                current_retry_count += 1
                self._guardrail_retry_counts[guardrail_index] = current_retry_count
            else:
                self.retry_count += 1
                current_retry_count = self.retry_count

            context = I18N_DEFAULT.errors("validation_error").format(
                guardrail_result_error=guardrail_result.error,
                task_output=task_output.raw,
            )
            if agent and agent.verbose:
                PRINTER.print(
                    content=f"Guardrail {guardrail_index if guardrail_index is not None else ''} blocked (attempt {attempt + 1}/{max_attempts}), retrying due to: {guardrail_result.error}\n",
                    color="yellow",
                )
            with (
                tool_failure_collector() as retry_failures,
                run_messages(self) as conversations,
            ):
                result = await agent.aexecute_task(
                    task=self,
                    context=context,
                    tools=tools,
                )

            if isinstance(result, BaseModel):
                raw = result.model_dump_json()
                if self.output_pydantic:
                    pydantic_output = result
                    json_output = None
                elif self.output_json:
                    pydantic_output = None
                    json_output = result.model_dump(mode="json")
                else:
                    pydantic_output = None
                    json_output = None
            else:
                raw = result
                pydantic_output, json_output = self._export_output_locally(result)

            task_output = TaskOutput(
                name=self.name or self.description,
                description=self.description,
                expected_output=self.expected_output,
                raw=raw,
                pydantic=pydantic_output,
                json_dict=json_output,
                agent=agent.role,
                output_format=self._get_output_format(),
                messages=conversations[-1] if conversations else agent.last_messages,  # type: ignore[attr-defined]
                tool_failures=merge_tool_failures(accumulated_failures, retry_failures),
            )
            accumulated_failures = list(task_output.tool_failures)

        return task_output


def validate_interpolated_path(path: str, template: str, label: str) -> str:
    """Check a file path after inputs were filled into ``template``.

    Inputs are caller-controlled, so they must not add traversal segments or
    make the path absolute. Only the developer's template may anchor it.
    """
    try:
        path = Task._validate_output_file_path(path, allow_templates=False, label=label)
        if _path_anchor(path) > _path_anchor(template):
            raise ValueError(f"Template inputs cannot make {label} an absolute path")
    except ValueError as e:
        raise ValueError(f"Interpolated {label} path failed validation: {e!s}") from e
    return path
