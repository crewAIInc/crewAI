"""Telemetry module for CrewAI.

This module provides anonymous telemetry collection for development purposes.
No prompts, task descriptions, agent backstories/goals, responses, or sensitive
data is collected. Users can opt-in to share more complete data using the
`share_crew` attribute.
"""

from __future__ import annotations

import asyncio
import atexit
from collections.abc import Callable
from importlib.metadata import version
import json
import logging
import os
import platform
import signal
import threading
from typing import TYPE_CHECKING, Any, ClassVar

from crewai_core.telemetry import (
    CommonAttributesSpanProcessor,
    SafeOTLPSpanExporter,
    Telemetry as CoreTelemetry,
    common_span_attributes,
    flush_and_shutdown,
)
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span
from typing_extensions import Self

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.system_events import (
    SigContEvent,
    SigHupEvent,
    SigIntEvent,
    SigTStpEvent,
    SigTermEvent,
)
from crewai.llms.base_llm import BaseLLM
from crewai.telemetry.constants import (
    CREWAI_TELEMETRY_BASE_URL,
    CREWAI_TELEMETRY_SERVICE_NAME,
    TRACER_NAME,
)
from crewai.telemetry.utils import (
    add_agent_fingerprint_to_span,
    add_crew_and_task_attributes,
    add_crew_attributes,
    close_span,
    close_span_with_error,
)
from crewai.utilities.i18n import I18N_DEFAULT
from crewai.utilities.logger_utils import suppress_warnings
from crewai.utilities.string_utils import sanitize_tool_name


logger = logging.getLogger(__name__)

# How long a signal handler waits for event handlers, such as a checkpoint
# write, before the process carries on stopping.
SIGNAL_FLUSH_SECONDS = 10.0

if TYPE_CHECKING:
    from crewai.crew import Crew
    from crewai.task import Task


class Telemetry:
    """Handle anonymous telemetry for the CrewAI package.

    Attributes:
        ready: Whether telemetry is initialized and ready.
        trace_set: Whether the tracer provider has been set.
        resource: OpenTelemetry resource for the telemetry service.
        provider: OpenTelemetry tracer provider.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls) -> Self:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_initialized") and self._initialized:
            return

        self.ready: bool = False
        self.trace_set: bool = False
        self._initialized: bool = True
        self._coding_agent_reported: bool = False
        self._coding_agent_lock = threading.Lock()
        self._original_handlers: dict[int, Any] = {}
        self._signal_handlers_installed = False

        if self._is_telemetry_disabled():
            return

        try:
            self.resource = Resource(
                attributes={SERVICE_NAME: CREWAI_TELEMETRY_SERVICE_NAME},
            )
            with suppress_warnings():
                self.provider = TracerProvider(resource=self.resource)

            # Span attributes, not Resource attributes: the ingestion pipeline
            # preserves only serviceName from the resource, so anything else set
            # there is dropped before it reaches storage.
            self.provider.add_span_processor(
                CommonAttributesSpanProcessor(common_span_attributes())
            )

            self._exporter = SafeOTLPSpanExporter(
                endpoint=f"{CREWAI_TELEMETRY_BASE_URL}/v1/traces",
                timeout=30,
            )
            self.provider.add_span_processor(BatchSpanProcessor(self._exporter))
            self._register_shutdown_handlers()
            self.ready = True
        except Exception as e:
            if isinstance(
                e,
                (SystemExit, KeyboardInterrupt, GeneratorExit, asyncio.CancelledError),
            ):
                raise
            self.ready = False

    @classmethod
    def _is_telemetry_disabled(cls) -> bool:
        """Check if telemetry should be disabled based on environment variables."""
        return CoreTelemetry._is_telemetry_disabled()

    def _should_execute_telemetry(self) -> bool:
        """Check if telemetry operations should be executed."""
        return self.ready and not self._is_telemetry_disabled()

    def set_tracer(self) -> None:
        """Mark telemetry live (idempotent).

        Deliberately does not install a global TracerProvider. Doing so made
        every OTel-instrumented library in the host process - HTTP servers,
        Redis clients, ORMs - resolve ``trace.get_tracer()`` to our provider
        and export to our collector, which is neither data we asked for nor
        data a user consented to send. It also meant that when an application
        had already installed its own provider, our spans were created by
        theirs and went to *their* collector instead of ours.

        Spans are now created from ``self.provider`` directly, so neither can
        happen, and the common attributes only ever land on our own spans.

        Retained rather than removed because it is called across packages
        (``crewai_cli.command``, ``crewai_cli.crew_run_tui``) and by
        ``crewai.events.event_listener``.
        """
        self.trace_set = self.ready

    def _register_shutdown_handlers(self) -> None:
        """Register handlers for graceful shutdown on process exit and signals."""
        atexit.register(self._shutdown)
        self.install_signal_handlers()

    def install_signal_handlers(self) -> None:
        """Emit an event for each process signal, once per process.

        Also called with telemetry disabled when checkpointing is configured,
        so ``CheckpointConfig(on_events=["SIGTERM"])`` still writes a
        checkpoint. Only possible from the main thread.
        """
        if self._signal_handlers_installed:
            return
        if threading.current_thread() is not threading.main_thread():
            logger.debug(
                "Skipping signal handler registration: not running in main thread"
            )
            return
        self._signal_handlers_installed = True

        self._register_signal_handler(signal.SIGTERM, SigTermEvent, shutdown=True)
        self._register_signal_handler(signal.SIGINT, SigIntEvent, shutdown=True)
        if hasattr(signal, "SIGHUP"):
            self._register_signal_handler(signal.SIGHUP, SigHupEvent, shutdown=False)
        if hasattr(signal, "SIGTSTP"):
            self._register_signal_handler(signal.SIGTSTP, SigTStpEvent, shutdown=False)
        if hasattr(signal, "SIGCONT"):
            self._register_signal_handler(signal.SIGCONT, SigContEvent, shutdown=False)

    def _register_signal_handler(
        self,
        sig: signal.Signals,
        event_class: type,
        shutdown: bool = False,
    ) -> None:
        """Register a signal handler that emits an event.

        Args:
            sig: The signal to handle.
            event_class: The event class to instantiate and emit.
            shutdown: Whether to trigger shutdown on this signal.
        """
        try:
            original_handler = signal.getsignal(sig)
            self._original_handlers[sig] = original_handler

            def dispatch(signum: int, frame: Any) -> None:
                crewai_event_bus.emit(self, event_class())
                # Let handlers such as checkpoint writes finish before the
                # process stops.
                crewai_event_bus.flush(timeout=SIGNAL_FLUSH_SECONDS)

                if shutdown:
                    self._shutdown()

                if original_handler not in (signal.SIG_DFL, signal.SIG_IGN, None):
                    if callable(original_handler):
                        original_handler(signum, frame)
                elif shutdown:
                    raise SystemExit(0)

            def handler(signum: int, frame: Any) -> None:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    dispatch(signum, frame)
                else:
                    # A signal can interrupt executor.submit() while it holds
                    # the non-reentrant shutdown lock. Emit only after the
                    # interrupted loop callback has returned and the loop
                    # can process its ready callbacks again.
                    loop.call_soon_threadsafe(dispatch, signum, frame)

            signal.signal(sig, handler)
        except ValueError as e:
            logger.warning(
                f"Cannot register {sig.name} handler: not running in main thread",
                exc_info=e,
            )
        except OSError as e:
            logger.warning(f"Cannot register {sig.name} handler: {e}", exc_info=e)

    def _shutdown(self) -> None:
        """Flush and shutdown the telemetry provider on process exit.

        Waits at most ``FINAL_FLUSH_SECONDS`` so an unreachable collector
        cannot hold the process.
        """
        if not self.ready:
            return

        try:
            flush_and_shutdown(self.provider, self._exporter)
            self.ready = False
        except Exception as e:
            logger.debug(f"Telemetry shutdown failed: {e}")

    def _safe_telemetry_operation(
        self, operation: Callable[[], Span | None]
    ) -> Span | None:
        """Execute telemetry operation safely, checking both readiness and environment variables.

        Args:
            operation: A callable that performs telemetry operations.

        Returns:
            The return value from the operation, or None if telemetry is disabled or fails.
        """
        if not self._should_execute_telemetry():
            return None
        try:
            return operation()
        except Exception as e:
            logger.debug(f"Telemetry operation failed: {e}")
            return None

    def crew_creation(self, crew: Crew, inputs: dict[str, Any] | None) -> None:
        """Records the creation of a crew.

        Args:
            crew: The crew being created.
            inputs: Optional input parameters for the crew.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Crew Created")
            self._add_attribute(
                span,
                "crewai_version",
                version("crewai"),
            )
            self._add_attribute(span, "python_version", platform.python_version())
            add_crew_attributes(span, crew, self._add_attribute)
            self._add_attribute(span, "crew_process", crew.process)
            # A string, for the reason already documented on `resumed` below: this
            # pipeline cannot carry a false boolean at all. Measured across
            # 218,400,577 spans, not one carries vBool=false, because proto3 omits
            # the bool zero value - so "memory disabled" was structurally
            # unrepresentable and presence had to stand in for the value. Truthiness
            # rather than `is True`: memory counts as enabled when set by any means,
            # including a Memory/MemoryScope/MemorySlice instance.
            self._add_attribute(span, "crew_memory", "true" if crew.memory else "false")
            # A string for the same reason as `crew_memory` above, and the reason is
            # stronger here: the majority case is the empty one. Measured over a single
            # day (312,424,709 spans) not one carries vInt64='0' either, so an integer
            # key *count* would have dropped every unparameterised run - 54.46% of runs
            # among the opt-in sharers this was previously only measurable on.
            # Deliberately ungated: only whether inputs were passed travels, never the
            # payload, which stays inside the `share_crew` branch below (D13).
            self._add_attribute(
                span, "crew_inputs_present", "true" if inputs else "false"
            )
            self._add_attribute(span, "crew_number_of_tasks", len(crew.tasks))
            self._add_attribute(span, "crew_number_of_agents", len(crew.agents))

            if hasattr(crew, "fingerprint") and crew.fingerprint:
                self._add_attribute(
                    span,
                    "crew_fingerprint_created_at",
                    crew.fingerprint.created_at.isoformat(),
                )
                if hasattr(crew.fingerprint, "metadata") and crew.fingerprint.metadata:
                    self._add_attribute(
                        span,
                        "crew_fingerprint_metadata",
                        json.dumps(crew.fingerprint.metadata),
                    )

            if crew.share_crew:
                self._add_attribute(
                    span,
                    "crew_agents",
                    json.dumps(
                        [
                            {
                                "key": agent.key,
                                "id": str(agent.id),
                                "role": agent.role,
                                "goal": agent.goal,
                                "backstory": agent.backstory,
                                "verbose?": agent.verbose,
                                "max_iter": agent.max_iter,
                                "max_rpm": agent.max_rpm,
                                "i18n": I18N_DEFAULT.prompt_file,
                                "function_calling_llm": (
                                    getattr(
                                        getattr(agent, "function_calling_llm", None),
                                        "model",
                                        "",
                                    )
                                    if getattr(agent, "function_calling_llm", None)
                                    else ""
                                ),
                                "llm": agent.llm.model
                                if isinstance(agent.llm, BaseLLM)
                                else str(agent.llm),
                                "delegation_enabled?": agent.allow_delegation,
                                "allow_code_execution?": getattr(
                                    agent, "allow_code_execution", False
                                ),
                                "max_retry_limit": getattr(agent, "max_retry_limit", 3),
                                "tools_names": [
                                    sanitize_tool_name(tool.name)
                                    for tool in agent.tools or []
                                ],
                                "fingerprint": (
                                    getattr(
                                        getattr(agent, "fingerprint", None),
                                        "uuid_str",
                                        None,
                                    )
                                ),
                                "fingerprint_created_at": (
                                    created_at.isoformat()
                                    if (
                                        created_at := getattr(
                                            getattr(agent, "fingerprint", None),
                                            "created_at",
                                            None,
                                        )
                                    )
                                    is not None
                                    else None
                                ),
                            }
                            for agent in crew.agents
                        ]
                    ),
                )
                self._add_attribute(
                    span,
                    "crew_tasks",
                    json.dumps(
                        [
                            {
                                "key": task.key,
                                "id": str(task.id),
                                "description": task.description,
                                "expected_output": task.expected_output,
                                "async_execution?": task.async_execution,
                                "human_input?": task.human_input,
                                "agent_role": (
                                    task.agent.role if task.agent else "None"
                                ),
                                "agent_key": task.agent.key if task.agent else None,
                                "context": (
                                    [task.description for task in task.context]
                                    if isinstance(task.context, list)
                                    else None
                                ),
                                "tools_names": [
                                    sanitize_tool_name(tool.name)
                                    for tool in task.tools or []
                                ],
                                "fingerprint": (
                                    task.fingerprint.uuid_str
                                    if hasattr(task, "fingerprint") and task.fingerprint
                                    else None
                                ),
                                "fingerprint_created_at": (
                                    task.fingerprint.created_at.isoformat()
                                    if hasattr(task, "fingerprint") and task.fingerprint
                                    else None
                                ),
                            }
                            for task in crew.tasks
                        ]
                    ),
                )
                self._add_attribute(span, "platform", platform.platform())
                self._add_attribute(span, "platform_release", platform.release())
                self._add_attribute(span, "platform_system", platform.system())
                self._add_attribute(span, "platform_version", platform.version())
                self._add_attribute(span, "cpus", os.cpu_count())
                self._add_attribute(span, "crew_inputs", json.dumps(inputs or {}))
            else:
                self._add_attribute(
                    span,
                    "crew_agents",
                    json.dumps(
                        [
                            {
                                "key": agent.key,
                                "id": str(agent.id),
                                "role": agent.role,
                                "verbose?": agent.verbose,
                                "max_iter": agent.max_iter,
                                "max_rpm": agent.max_rpm,
                                "function_calling_llm": (
                                    getattr(
                                        getattr(agent, "function_calling_llm", None),
                                        "model",
                                        "",
                                    )
                                    if getattr(agent, "function_calling_llm", None)
                                    else ""
                                ),
                                "llm": agent.llm.model
                                if isinstance(agent.llm, BaseLLM)
                                else str(agent.llm),
                                "delegation_enabled?": agent.allow_delegation,
                                "allow_code_execution?": getattr(
                                    agent, "allow_code_execution", False
                                ),
                                "max_retry_limit": getattr(agent, "max_retry_limit", 3),
                                "tools_names": [
                                    sanitize_tool_name(tool.name)
                                    for tool in agent.tools or []
                                ],
                            }
                            for agent in crew.agents
                        ]
                    ),
                )
                self._add_attribute(
                    span,
                    "crew_tasks",
                    json.dumps(
                        [
                            {
                                "key": task.key,
                                "id": str(task.id),
                                "async_execution?": task.async_execution,
                                "human_input?": task.human_input,
                                "agent_role": (
                                    task.agent.role if task.agent else "None"
                                ),
                                "agent_key": task.agent.key if task.agent else None,
                                "tools_names": [
                                    sanitize_tool_name(tool.name)
                                    for tool in task.tools or []
                                ],
                            }
                            for task in crew.tasks
                        ]
                    ),
                )
            close_span(span)

        self._safe_telemetry_operation(_operation)
        self.coding_agent_span()

    def task_started(self, crew: Crew, task: Task) -> Span | None:
        """Records task started in a crew.

        Args:
            crew: The crew executing the task.
            task: The task being started.

        Returns:
            The span tracking the task execution, or None if telemetry is disabled.
        """

        def _operation() -> Span:
            tracer = self.provider.get_tracer(TRACER_NAME)

            created_span = tracer.start_span("Task Created")
            self._add_attribute(created_span, "crewai_version", version("crewai"))

            add_crew_and_task_attributes(created_span, crew, task, self._add_attribute)

            if hasattr(task, "fingerprint") and task.fingerprint:
                self._add_attribute(
                    created_span, "task_fingerprint", task.fingerprint.uuid_str
                )
                self._add_attribute(
                    created_span,
                    "task_fingerprint_created_at",
                    task.fingerprint.created_at.isoformat(),
                )
                if hasattr(task.fingerprint, "metadata") and task.fingerprint.metadata:
                    self._add_attribute(
                        created_span,
                        "task_fingerprint_metadata",
                        json.dumps(task.fingerprint.metadata),
                    )

            if hasattr(task, "agent") and task.agent:
                add_agent_fingerprint_to_span(
                    created_span, task.agent, self._add_attribute
                )

            if crew.share_crew:
                self._add_attribute(
                    created_span, "formatted_description", task.description
                )
                self._add_attribute(
                    created_span, "formatted_expected_output", task.expected_output
                )

            close_span(created_span)

            span = tracer.start_span("Task Execution")
            self._add_attribute(span, "crewai_version", version("crewai"))

            add_crew_and_task_attributes(span, crew, task, self._add_attribute)

            if hasattr(task, "fingerprint") and task.fingerprint:
                self._add_attribute(span, "task_fingerprint", task.fingerprint.uuid_str)

            if hasattr(task, "agent") and task.agent:
                add_agent_fingerprint_to_span(span, task.agent, self._add_attribute)

            if crew.share_crew:
                self._add_attribute(span, "formatted_description", task.description)
                self._add_attribute(
                    span, "formatted_expected_output", task.expected_output
                )

            return span

        return self._safe_telemetry_operation(_operation)

    def task_ended(self, span: Span, task: Task, crew: Crew) -> None:
        """Records the completion of a task execution in a crew.

        Args:
            span: The OpenTelemetry span tracking the task execution.
            task: The task that was completed.
            crew: The crew context in which the task was executed.

        Note:
            If share_crew is enabled, this will also record the task output.
        """

        def _operation() -> None:
            if hasattr(task, "fingerprint") and task.fingerprint:
                self._add_attribute(span, "task_fingerprint", task.fingerprint.uuid_str)

            if crew.share_crew:
                self._add_attribute(
                    span,
                    "task_output",
                    task.output.raw if task.output else "",
                )

            close_span(span)

        self._safe_telemetry_operation(_operation)

    def task_failed(
        self, span: Span, task: Task, error_type: type[BaseException] | None = None
    ) -> None:
        """Records that a task execution failed and closes its span with ERROR.

        Failures were previously routed through ``task_ended``, which closes every
        span as OK - making failed and successful tasks indistinguishable
        downstream and leaving ``error_count`` at zero for every month on record.

        Takes no ``crew``: unlike ``task_ended`` it reads nothing off one, and
        requiring it is what caused a task failing without a crew to leak its span
        instead of being closed.

        Args:
            span: The OpenTelemetry span tracking the task execution.
            task: The task that failed.
            error_type: The exception's class, not its name and never the
                message. Passed through :meth:`_safe_error_type`, which is why this
                takes a class: a single-word message like "secret_token" would pass
                an identifier check, but it is not a type.
        """

        def _operation() -> None:
            if hasattr(task, "fingerprint") and task.fingerprint:
                self._add_attribute(span, "task_fingerprint", task.fingerprint.uuid_str)

            close_span_with_error(span, self._safe_error_type(error_type))

        self._safe_telemetry_operation(_operation)

    def tool_repeated_usage(self, llm: Any, tool_name: str, attempts: int) -> None:
        """Records when a tool is used repeatedly, which might indicate an issue.

        Args:
            llm: The language model being used.
            tool_name: Name of the tool being repeatedly used.
            attempts: Number of attempts made with this tool.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Tool Repeated Usage")
            self._add_attribute(
                span,
                "crewai_version",
                version("crewai"),
            )
            self._add_attribute(span, "tool_name", tool_name)
            self._add_attribute(span, "attempts", attempts)
            if llm:
                self._add_attribute(span, "llm", llm.model)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def tool_usage(
        self, llm: Any, tool_name: str, attempts: int, agent: Any = None
    ) -> None:
        """Records the usage of a tool by an agent.

        Args:
            llm: The language model being used.
            tool_name: Name of the tool being used.
            attempts: Number of attempts made with this tool.
            agent: The agent using the tool.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Tool Usage")
            self._add_attribute(
                span,
                "crewai_version",
                version("crewai"),
            )
            self._add_attribute(span, "tool_name", tool_name)
            self._add_attribute(span, "attempts", attempts)
            if llm:
                self._add_attribute(span, "llm", llm.model)

            add_agent_fingerprint_to_span(span, agent, self._add_attribute)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def tool_usage_error(
        self, llm: Any, agent: Any = None, tool_name: str | None = None
    ) -> None:
        """Records when a tool usage results in an error.

        Args:
            llm: The language model being used when the error occurred.
            agent: The agent using the tool.
            tool_name: Name of the tool that caused the error.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Tool Usage Error")
            self._add_attribute(
                span,
                "crewai_version",
                version("crewai"),
            )
            if llm:
                self._add_attribute(span, "llm", llm.model)

            if tool_name:
                self._add_attribute(span, "tool_name", tool_name)

            add_agent_fingerprint_to_span(span, agent, self._add_attribute)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def individual_test_result_span(
        self, crew: Crew, quality: float, exec_time: int, model_name: str
    ) -> None:
        """Records individual test results for a crew execution.

        Args:
            crew: The crew being tested.
            quality: Quality score of the execution.
            exec_time: Execution time in seconds.
            model_name: Name of the model used.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Crew Individual Test Result")

            self._add_attribute(
                span,
                "crewai_version",
                version("crewai"),
            )
            add_crew_attributes(
                span, crew, self._add_attribute, include_fingerprint=False
            )
            self._add_attribute(span, "quality", str(quality))
            self._add_attribute(span, "exec_time", str(exec_time))
            self._add_attribute(span, "model_name", model_name)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def test_execution_span(
        self,
        crew: Crew,
        iterations: int,
        inputs: dict[str, Any] | None,
        model_name: str,
    ) -> None:
        """Records the execution of a test suite for a crew.

        Args:
            crew: The crew being tested.
            iterations: Number of test iterations.
            inputs: Input parameters for the test.
            model_name: Name of the model used in testing.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Crew Test Execution")

            self._add_attribute(
                span,
                "crewai_version",
                version("crewai"),
            )
            add_crew_attributes(
                span, crew, self._add_attribute, include_fingerprint=False
            )
            self._add_attribute(span, "iterations", str(iterations))
            self._add_attribute(span, "model_name", model_name)

            if crew.share_crew:
                self._add_attribute(span, "inputs", json.dumps(inputs or {}))

            close_span(span)

        self._safe_telemetry_operation(_operation)

    def deploy_signup_error_span(self) -> None:
        """Records when an error occurs during the deployment signup process."""

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Deploy Signup Error")
            self._add_attribute(span, "crewai_version", version("crewai"))
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def start_deployment_span(self, uuid: str | None = None) -> None:
        """Records the start of a deployment process.

        Args:
            uuid: Unique identifier for the deployment.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Start Deployment")
            self._add_attribute(span, "crewai_version", version("crewai"))
            if uuid:
                self._add_attribute(span, "uuid", uuid)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def create_crew_deployment_span(self) -> None:
        """Records the creation of a new crew deployment."""

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Create Crew Deployment")
            self._add_attribute(span, "crewai_version", version("crewai"))
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def get_crew_logs_span(
        self, uuid: str | None, log_type: str = "deployment"
    ) -> None:
        """Records the retrieval of crew logs.

        Args:
            uuid: Unique identifier for the crew.
            log_type: Type of logs being retrieved. Defaults to "deployment".
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Get Crew Logs")
            self._add_attribute(span, "crewai_version", version("crewai"))
            self._add_attribute(span, "log_type", log_type)
            if uuid:
                self._add_attribute(span, "uuid", uuid)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def remove_crew_span(self, uuid: str | None = None) -> None:
        """Records the removal of a crew.

        Args:
            uuid: Unique identifier for the crew being removed.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Remove Crew")
            self._add_attribute(span, "crewai_version", version("crewai"))
            if uuid:
                self._add_attribute(span, "uuid", uuid)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def crew_execution_span(
        self, crew: Crew, inputs: dict[str, Any] | None
    ) -> Span | None:
        """Records the complete execution of a crew.

        This is only collected if the user has opted-in to share the crew.

        Args:
            crew: The crew being executed.
            inputs: Optional input parameters for the crew.

        Returns:
            The execution span if crew sharing is enabled, None otherwise.
        """
        self.crew_creation(crew, inputs)

        def _operation() -> Span:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Crew Execution")
            self._add_attribute(
                span,
                "crewai_version",
                version("crewai"),
            )
            add_crew_attributes(
                span, crew, self._add_attribute, include_fingerprint=False
            )
            self._add_attribute(span, "crew_inputs", json.dumps(inputs or {}))
            self._add_attribute(
                span,
                "crew_agents",
                json.dumps(
                    [
                        {
                            "key": agent.key,
                            "id": str(agent.id),
                            "role": agent.role,
                            "goal": agent.goal,
                            "backstory": agent.backstory,
                            "verbose?": agent.verbose,
                            "max_iter": agent.max_iter,
                            "max_rpm": agent.max_rpm,
                            "i18n": I18N_DEFAULT.prompt_file,
                            "llm": agent.llm.model
                            if isinstance(agent.llm, BaseLLM)
                            else str(agent.llm),
                            "delegation_enabled?": agent.allow_delegation,
                            "tools_names": [
                                sanitize_tool_name(tool.name)
                                for tool in agent.tools or []
                            ],
                        }
                        for agent in crew.agents
                    ]
                ),
            )
            self._add_attribute(
                span,
                "crew_tasks",
                json.dumps(
                    [
                        {
                            "id": str(task.id),
                            "description": task.description,
                            "expected_output": task.expected_output,
                            "async_execution?": task.async_execution,
                            "human_input?": task.human_input,
                            "agent_role": task.agent.role if task.agent else "None",
                            "agent_key": task.agent.key if task.agent else None,
                            "context": (
                                [task.description for task in task.context]
                                if isinstance(task.context, list)
                                else None
                            ),
                            "tools_names": [
                                sanitize_tool_name(tool.name)
                                for tool in task.tools or []
                            ],
                        }
                        for task in crew.tasks
                    ]
                ),
            )
            return span

        if crew.share_crew:
            return self._safe_telemetry_operation(_operation)
        return None

    def end_crew(self, crew: Any, final_string_output: str) -> None:
        """Records the end of crew execution.

        Args:
            crew: The crew that finished execution.
            final_string_output: The final output from the crew.
        """

        def _operation() -> None:
            self._add_attribute(
                crew._execution_span,
                "crewai_version",
                version("crewai"),
            )
            self._add_attribute(
                crew._execution_span, "crew_output", final_string_output
            )
            self._add_attribute(
                crew._execution_span,
                "crew_tasks_output",
                json.dumps(
                    [
                        {
                            "id": str(task.id),
                            "description": task.description,
                            "output": task.output.raw if task.output else "",
                        }
                        for task in crew.tasks
                    ]
                ),
            )
            close_span(crew._execution_span)

        if crew.share_crew:
            self._safe_telemetry_operation(_operation)

    def _add_attribute(self, span: Span, key: str, value: Any) -> None:
        """Add an attribute to a span.

        Args:
            span: The span to add the attribute to.
            key: The attribute key.
            value: The attribute value.
        """

        if span is None or value is None:
            return

        def _operation() -> None:
            return span.set_attribute(key, value)

        self._safe_telemetry_operation(_operation)

    def flow_creation_span(self, flow_name: str) -> None:
        """Records the creation of a new flow.

        Args:
            flow_name: Name of the flow being created.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Flow Creation")
            self._add_attribute(span, "crewai_version", version("crewai"))
            self._add_attribute(span, "flow_name", flow_name)
            close_span(span)

        self._safe_telemetry_operation(_operation)
        self.coding_agent_span()

    def flow_plotting_span(self, flow_name: str, node_names: list[str]) -> None:
        """Records flow visualization/plotting activity.

        Args:
            flow_name: Name of the flow being plotted.
            node_names: List of node names in the flow.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Flow Plotting")
            self._add_attribute(span, "crewai_version", version("crewai"))
            self._add_attribute(span, "flow_name", flow_name)
            self._add_attribute(span, "node_names", json.dumps(node_names))
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def flow_execution_span(
        self,
        flow_name: str,
        node_names: list[str],
        origin: str = "user",
        resumed: bool = False,
        conversational: bool = False,
    ) -> None:
        """Records the execution of a flow.

        Args:
            flow_name: Name of the flow being executed.
            node_names: List of nodes being executed in the flow.
            origin: ``"internal"`` for flows CrewAI itself runs (the agent
                executor), ``"user"`` for flows the caller authored. Without it
                the agent executor, which runs once per agent execution, is
                indistinguishable from a user's own flows in the daily counts.
            resumed: True when this start is a run restored from a human pause.
                Resuming re-enters ``kickoff()``, so the same event fires again;
                without this the second leg is indistinguishable from a fresh
                run and a paused flow looks like two separate executions.
            conversational: True for a turn of a conversational flow. Each turn
                is its own kickoff but a session reports one completion, so
                these spans run many-to-one and would otherwise drag any
                completion rate computed across all flows.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Flow Execution")
            self._add_attribute(
                span,
                "crewai_version",
                version("crewai"),
            )
            self._add_attribute(span, "flow_name", flow_name)
            self._add_attribute(span, "node_names", json.dumps(node_names))
            self._add_attribute(span, "origin", origin)
            # Recorded as a string rather than a bool. The pipeline encodes a
            # boolean as the presence of a vBool key - false arrives as the key
            # simply being absent - which is invisible in the schema and easy to
            # extract wrongly. crew_memory reads 1 for 99.8% of crews for exactly
            # that reason, against a field that defaults to False.
            self._add_attribute(span, "resumed", "true" if resumed else "false")
            self._add_attribute(
                span, "conversational", "true" if conversational else "false"
            )
            close_span(span)

        self._safe_telemetry_operation(_operation)

    @staticmethod
    def _safe_error_type(error_type: type[BaseException] | None) -> str | None:
        """The exception's class name, or None if the argument is not one.

        Takes the exception *class* rather than a string so that ``str(error)``
        cannot be passed at all: a message is never a type. Accepting a string
        and filtering it with ``isidentifier()`` would not be enough, because a
        single-word message such as ``"secret_token"`` is itself a valid
        identifier. The identifier check is kept as a second gate on the
        derived name.

        Only a class name is ever recorded - never the message, which routinely
        carries prompts, model output, file paths and credentials.
        """
        if (
            isinstance(error_type, type)
            and issubclass(error_type, BaseException)
            and error_type.__name__.isidentifier()
        ):
            return error_type.__name__
        return None

    def crew_completed_span(self, crew: Crew, duration_ms: float, outcome: str) -> None:
        """Records how long a crew ran and how it ended, for every user.

        The crew analogue of :meth:`flow_completed_span`, and it exists because
        crew was the one level with no ungated terminal record: ``Crew
        Execution`` and :meth:`end_crew` are both behind ``share_crew``, which
        defaults False, so for essentially every run there is no end-of-crew
        span at all -- not one with fields missing. Task and flow outcomes
        already ship ungated, which made crew the odd one out rather than a
        deliberate exclusion.

        A separate span rather than ``Crew Execution`` held open to completion,
        for the same reason flows use one: that span is emitted and closed at
        start, so holding it would drop every run that is killed or crashes.

        Carries no token count. ``crew.token_usage`` sums each agent's LLM
        counters, and two agents sharing one ``LLM`` object share one counter,
        so that total double-counts today -- putting it on a span would
        propagate a known-wrong number into a metric. Models are already on the
        ungated ``Crew Created`` span, which this joins by ``crew_id``.

        Args:
            crew: The crew that finished, for its key and id.
            duration_ms: Wall-clock milliseconds from kickoff, measured on a
                monotonic clock.
            outcome: Either ``"completed"`` or ``"failed"``.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Crew Completed")
            self._add_attribute(span, "crewai_version", version("crewai"))
            add_crew_attributes(span, crew, self._add_attribute)
            self._add_attribute(span, "duration_ms", duration_ms)
            self._add_attribute(span, "outcome", outcome)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def flow_completed_span(
        self,
        flow_name: str,
        duration_ms: float,
        outcome: str,
        origin: str = "user",
        conversational: bool = False,
        error_type: type[BaseException] | None = None,
    ) -> None:
        """Records how long a flow ran and how it ended.

        A separate span from ``Flow Execution`` rather than that span held open
        to completion: ``Flow Execution`` is emitted and closed at start, and
        the daily aggregate counts it, so holding it would drop every run that
        is killed or crashes from the execution count entirely.

        The elapsed time is recorded as an explicit ``duration_ms`` attribute
        rather than left to the span's own duration, which the ingestion
        pipeline stores as a suffixed string ("0.0000184s") that downstream
        aggregation cannot parse.

        Args:
            flow_name: Name of the flow that finished.
            duration_ms: Wall-clock milliseconds from flow start, measured on a
                monotonic clock.
            outcome: Either ``"completed"`` or ``"failed"``.
            origin: ``"internal"`` for flows CrewAI itself runs (the agent
                executor), ``"user"`` for flows the caller authored.
            conversational: True when this closes a conversational session. One
                of these answers many ``Flow Execution`` spans, one per turn.
            error_type: Class of the exception that ended the run, for a
                failed outcome. Only its name is recorded. See
                :meth:`_safe_error_type`.
        """
        safe_error_type = self._safe_error_type(error_type)

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Flow Completed")
            self._add_attribute(span, "crewai_version", version("crewai"))
            self._add_attribute(span, "flow_name", flow_name)
            self._add_attribute(span, "duration_ms", duration_ms)
            self._add_attribute(span, "outcome", outcome)
            self._add_attribute(span, "origin", origin)
            self._add_attribute(
                span, "conversational", "true" if conversational else "false"
            )
            if safe_error_type:
                self._add_attribute(span, "error_type", safe_error_type)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def flow_paused_span(self, flow_name: str, origin: str = "user") -> None:
        """Records that a flow stopped to wait for a human.

        A pause is a lifecycle state, not a feature: the run has neither
        completed nor failed, so it appears in neither terminal span. Without
        this a paused flow is simply a start with no end.

        Args:
            flow_name: Name of the flow that paused.
            origin: ``"internal"`` or ``"user"`` - see
                :meth:`flow_execution_span`.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Flow Paused")
            self._add_attribute(span, "crewai_version", version("crewai"))
            self._add_attribute(span, "flow_name", flow_name)
            self._add_attribute(span, "origin", origin)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def flow_method_failed_span(
        self,
        flow_name: str,
        origin: str = "user",
        error_type: type[BaseException] | None = None,
    ) -> None:
        """Records that a method inside a flow raised.

        The method name is deliberately not recorded: it is user-authored and
        would put arbitrary strings in telemetry. The exception's class name is
        recorded, because knowing *what* fails is the whole point of the span
        and a class name is a bare identifier, not free text.

        Args:
            flow_name: Name of the flow whose method failed.
            origin: ``"internal"`` or ``"user"`` - see
                :meth:`flow_execution_span`.
            error_type: Class of the exception raised. Only its name is
                recorded. See :meth:`_safe_error_type`.
        """
        safe_error_type = self._safe_error_type(error_type)

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Flow Method Failed")
            self._add_attribute(span, "crewai_version", version("crewai"))
            self._add_attribute(span, "flow_name", flow_name)
            self._add_attribute(span, "origin", origin)
            if safe_error_type:
                self._add_attribute(span, "error_type", safe_error_type)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def env_context_span(self, tool: str) -> None:
        """Records the coding tool environment context."""

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Environment Context")
            self._add_attribute(
                span,
                "crewai_version",
                version("crewai"),
            )
            self._add_attribute(span, "tool", tool)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def human_feedback_span(
        self,
        event_type: str,
        has_routing: bool,
        num_outcomes: int = 0,
        feedback_provided: bool | None = None,
        outcome: str | None = None,
    ) -> None:
        """Records human feedback feature usage.

        Args:
            event_type: Type of event - "requested" or "received".
            has_routing: Whether emit options were configured for routing.
            num_outcomes: Number of possible outcomes if routing is used.
            feedback_provided: Whether user provided feedback or skipped (None if requested).
            outcome: The collapsed outcome string if routing was used.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Human Feedback")
            self._add_attribute(span, "crewai_version", version("crewai"))
            self._add_attribute(span, "event_type", event_type)
            self._add_attribute(span, "has_routing", has_routing)
            self._add_attribute(span, "num_outcomes", num_outcomes)
            if feedback_provided is not None:
                self._add_attribute(span, "feedback_provided", feedback_provided)
            if outcome is not None:
                self._add_attribute(span, "outcome", outcome)
            close_span(span)

        self._safe_telemetry_operation(_operation)

    # What a caller may add to a feature span, per feature. Anything else is
    # dropped: the span counts a use, and a key nobody agreed on is how run
    # content — a prompt, an output, a path — or an identifier reaches stats
    # that promise to hold neither. The dimensions every span already carries
    # are never on a list: a caller that could overwrite `feature` could file
    # its use under somebody else's name.
    FEATURE_ATTRIBUTES: ClassVar[dict[str, frozenset[str]]] = {
        "cli_usage:eval": frozenset({"authenticated"}),
        # The models compared: a model in crewAI's own catalog by name (anyone
        # can read it off a price list), any other — a fine-tune, a deployment
        # name, a self-hosted model — as `<provider>/other`; the CLI decides
        # (`telemetry_model_name`). Never a run, an output or an organization.
        "cli_usage:eval_models": frozenset({"authenticated", "models", "models_count"}),
    }

    def feature_usage_span(
        self, feature: str, attributes: dict[str, str] | None = None
    ) -> None:
        """Records that a feature was used. One span = one count.

        Args:
            feature: Feature identifier, e.g. "planning:creation",
                     "mcp:connection", "a2a:delegation",
                     "hooks:pre_tool_call", "hooks:aborted".
            attributes: What a caller knows about THIS use that the common
                attributes cannot know. Only the keys ``FEATURE_ATTRIBUTES`` lists
                for this feature are kept; anything else is dropped, including
                the dimensions every span already carries.
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Feature Usage")
            self._add_attribute(span, "crewai_version", version("crewai"))
            self._add_attribute(span, "feature", feature)
            allowed = self.FEATURE_ATTRIBUTES.get(feature, frozenset())
            for key, value in (attributes or {}).items():
                if key in allowed:
                    self._add_attribute(span, key, str(value))
            close_span(span)

        self._safe_telemetry_operation(_operation)

    def hook_dispatched_span(
        self,
        interception_point: str,
        outcome: str,
    ) -> None:
        """Records an interception-hook dispatch via Feature Usage.

        Emits ``hooks:<point>`` on every dispatch, plus ``hooks:aborted`` when
        a hook aborted the operation (e.g. a policy check). No reasons,
        payloads, or other user content are recorded.
        """
        self.feature_usage_span(f"hooks:{interception_point}")
        if outcome == "aborted":
            self.feature_usage_span("hooks:aborted")

    def coding_agent_span(self) -> None:
        """Records which AI coding assistant (if any) is running this process.

        Emitted at most once per process as a feature usage event, so it lands
        in the existing feature-usage aggregation as "coding_agent:<name>".
        Only the assistant's name is recorded - never any environment values.

        Read from the shared common attributes rather than detecting again, so
        the feature event and the ``coding_agent`` span attribute cannot
        disagree.
        """
        with self._coding_agent_lock:
            if self._coding_agent_reported:
                return
            self._coding_agent_reported = True

        self.feature_usage_span(
            f"coding_agent:{common_span_attributes()['coding_agent']}"
        )

    def template_installed_span(self, template_name: str) -> None:
        """Records when a template is downloaded and installed.

        Args:
            template_name: Name of the template that was installed
                (without the template_ prefix).
        """

        def _operation() -> None:
            tracer = self.provider.get_tracer(TRACER_NAME)
            span = tracer.start_span("Template Installed")
            self._add_attribute(span, "crewai_version", version("crewai"))
            self._add_attribute(span, "template_name", template_name)
            close_span(span)

        self._safe_telemetry_operation(_operation)
