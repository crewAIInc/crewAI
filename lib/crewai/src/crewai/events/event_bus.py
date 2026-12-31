"""Event bus for managing and dispatching events in CrewAI.

This module provides a singleton event bus that allows registration and handling
of events throughout the CrewAI system, supporting both synchronous and asynchronous
event handlers with optional dependency management.
"""

from __future__ import annotations

import asyncio
import atexit
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import contextvars
import logging
import threading
from typing import TYPE_CHECKING, Any, Final, ParamSpec, TypeVar

from typing_extensions import Self


if TYPE_CHECKING:
    from crewai.crew import Crew
    from crewai.state.runtime import RuntimeState

from crewai.events.base_events import BaseEvent, get_next_emission_sequence
from crewai.events.depends import Depends
from crewai.events.event_context import (
    SCOPE_ENDING_EVENTS,
    SCOPE_STARTING_EVENTS,
    VALID_EVENT_PAIRS,
    get_current_parent_id,
    get_enclosing_parent_id,
    get_last_event_id,
    get_triggering_event_id,
    handle_empty_pop,
    handle_mismatch,
    pop_event_scope,
    push_event_scope,
    set_last_event_id,
)
from crewai.events.handler_graph import build_execution_plan
from crewai.events.stream_context import publish_stream_event
from crewai.events.types.event_bus_types import (
    AsyncHandler,
    AsyncHandlerSet,
    ExecutionPlan,
    Handler,
    SyncHandler,
    SyncHandlerSet,
)
from crewai.events.types.llm_events import LLMStreamChunkEvent
from crewai.events.utils.console_formatter import ConsoleFormatter
from crewai.events.utils.handlers import (
    _get_param_count,
    is_async_handler,
    is_call_handler_safe,
)
from crewai.utilities.rw_lock import RWLock


logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


_replaying: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "crewai_event_replaying", default=False
)


def is_replaying() -> bool:
    """Return True if the current context is dispatching a replayed event.

    Listeners with side effects (checkpoint writes, external API calls that
    should not be repeated) should early-return when this is true. Listeners
    whose purpose is reconstructing timeline state (trace batch, console
    formatter) should ignore the flag and process replayed events normally.
    """
    return _replaying.get()


_runtime_state_var: contextvars.ContextVar[RuntimeState | None] = (
    contextvars.ContextVar("crewai_runtime_state", default=None)
)
_registered_entity_ids_var: contextvars.ContextVar[set[int] | None] = (
    contextvars.ContextVar("crewai_registered_entity_ids", default=None)
)
_runtime_scope_depth: contextvars.ContextVar[int] = contextvars.ContextVar(
    "crewai_runtime_scope_depth", default=0
)
_active_crew_var: contextvars.ContextVar[Crew | None] = contextvars.ContextVar(
    "crewai_active_crew", default=None
)


def get_active_crew() -> Crew | None:
    """Return the Crew currently executing in this context, if any."""
    return _active_crew_var.get()


def _crew_owns_agent(crew: Any, agent: Any) -> bool:
    """Return whether *agent* (or a run-copy with its id) belongs to *crew*."""
    agent_id = getattr(agent, "id", None)
    manager = getattr(crew, "manager_agent", None)
    if manager is agent or (
        manager is not None
        and agent_id is not None
        and getattr(manager, "id", None) == agent_id
    ):
        return True
    for member in getattr(crew, "agents", ()) or ():
        if member is agent or (
            agent_id is not None and getattr(member, "id", None) == agent_id
        ):
            return True
    for task in getattr(crew, "tasks", ()) or ():
        task_agent = getattr(task, "agent", None)
        if task_agent is agent or (
            task_agent is not None
            and agent_id is not None
            and getattr(task_agent, "id", None) == agent_id
        ):
            return True
    return False


class CrewAIEventsBus:
    """Singleton event bus for handling events in CrewAI.

    This class manages event registration and emission for both synchronous
    and asynchronous event handlers, automatically scheduling async handlers
    in a dedicated background event loop.

    Synchronous handlers execute in a thread pool executor to ensure completion
    before program exit. Asynchronous handlers execute in a dedicated event loop
    running in a daemon thread, with graceful shutdown waiting for completion.

    Attributes:
        _instance: Singleton instance of the event bus
        _instance_lock: Reentrant lock for singleton initialization (class-level)
        _rwlock: Read-write lock for handler registration and access (instance-level)
        _sync_handlers: Mapping of event types to registered synchronous handlers
        _async_handlers: Mapping of event types to registered asynchronous handlers
        _sync_executor: Thread pool executor for running synchronous handlers
        _loop: Dedicated asyncio event loop for async handler execution
        _loop_thread: Background daemon thread running the event loop
        _console: Console formatter for error output
    """

    _instance: Self | None = None
    _instance_lock: threading.RLock = threading.RLock()
    _rwlock: RWLock
    _sync_handlers: dict[type[BaseEvent], SyncHandlerSet]
    _async_handlers: dict[type[BaseEvent], AsyncHandlerSet]
    _inline_handlers: dict[type[BaseEvent], SyncHandlerSet]
    _handler_dependencies: dict[type[BaseEvent], dict[Handler, list[Depends[Any]]]]
    _execution_plan_cache: dict[type[BaseEvent], ExecutionPlan]
    _console: ConsoleFormatter
    _shutting_down: bool
    _pending_futures: set[Future[Any]]
    _futures_lock: threading.Lock
    _executor_initialized: bool
    _has_pending_events: bool

    def __new__(cls) -> Self:
        """Create or return the singleton instance.

        Returns:
            The singleton CrewAIEventsBus instance
        """
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialize()
        return cls._instance

    def _initialize(self) -> None:
        """Initialize the event bus internal state.

        Creates handler dictionaries. The thread pool executor and event loop
        are lazily initialized on first emit() to avoid overhead when events
        are never emitted.
        """
        self._shutting_down = False
        self._rwlock = RWLock()
        self._pending_futures: set[Future[Any]] = set()
        self._futures_lock = threading.Lock()
        self._sync_handlers: dict[type[BaseEvent], SyncHandlerSet] = {}
        self._async_handlers: dict[type[BaseEvent], AsyncHandlerSet] = {}
        self._inline_handlers: dict[type[BaseEvent], SyncHandlerSet] = {}
        self._handler_dependencies: dict[
            type[BaseEvent], dict[Handler, list[Depends[Any]]]
        ] = {}
        self._execution_plan_cache: dict[type[BaseEvent], ExecutionPlan] = {}
        self._console = ConsoleFormatter()
        self._executor_initialized = False
        self._has_pending_events = False

    def _ensure_executor_initialized(self) -> None:
        """Lazily initialize the thread pool executor and event loop.

        Called on first emit() to avoid startup overhead when events are never used.
        Thread-safe via double-checked locking.
        """
        if self._executor_initialized:
            return

        with self._instance_lock:
            if self._executor_initialized:
                return

            self._sync_executor = ThreadPoolExecutor(
                max_workers=10,
                thread_name_prefix="CrewAISyncHandler",
            )

            self._loop = asyncio.new_event_loop()
            self._loop_thread = threading.Thread(
                target=self._run_loop,
                name="CrewAIEventsLoop",
                daemon=True,
            )
            self._loop_thread.start()
            self._executor_initialized = True

    def _track_future(self, future: Future[Any]) -> Future[Any]:
        """Track a future and set up automatic cleanup when it completes.

        Args:
            future: The future to track

        Returns:
            The same future for chaining
        """
        with self._futures_lock:
            self._pending_futures.add(future)

        def _cleanup(f: Future[Any]) -> None:
            with self._futures_lock:
                self._pending_futures.discard(f)

        future.add_done_callback(_cleanup)
        return future

    def _run_loop(self) -> None:
        """Run the background async event loop."""
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _register_handler(
        self,
        event_type: type[BaseEvent],
        handler: Callable[..., Any],
        dependencies: list[Depends[Any]] | None = None,
    ) -> None:
        """Register a handler for the given event type.

        Args:
            event_type: The event class to listen for
            handler: The handler function to register
            dependencies: Optional list of dependencies
        """
        with self._rwlock.w_locked():
            if is_async_handler(handler):
                existing_async = self._async_handlers.get(event_type, frozenset())
                self._async_handlers[event_type] = existing_async | {handler}
            else:
                existing_sync = self._sync_handlers.get(event_type, frozenset())
                self._sync_handlers[event_type] = existing_sync | {handler}

            if dependencies:
                if event_type not in self._handler_dependencies:
                    self._handler_dependencies[event_type] = {}
                self._handler_dependencies[event_type][handler] = dependencies

            self._execution_plan_cache.pop(event_type, None)

    def _register_inline_handler(
        self, event_type: type[BaseEvent], handler: SyncHandler
    ) -> None:
        """Register a sync handler that runs on the emitting thread.

        Inline handlers run before ``emit`` returns, so they observe entity
        state exactly as it was when the event fired. Use them only for work
        that must be consistent with that moment, such as checkpoint writes.

        Args:
            event_type: The event class to listen for
            handler: The handler function to register
        """
        with self._rwlock.w_locked():
            existing = self._inline_handlers.get(event_type, frozenset())
            self._inline_handlers[event_type] = existing | {handler}

    def on(
        self,
        event_type: type[BaseEvent],
        depends_on: Depends[Any] | list[Depends[Any]] | None = None,
    ) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """Decorator to register an event handler for a specific event type.

        Handlers can accept 2 or 3 arguments:
            - ``(source, event)`` — standard handler
            - ``(source, event, state: RuntimeState)`` — handler with runtime state

        Args:
            event_type: The event class to listen for
            depends_on: Optional dependency or list of dependencies.

        Returns:
            Decorator function that registers the handler
        """

        def decorator(handler: Callable[P, R]) -> Callable[P, R]:
            """Register the handler and return it unchanged.

            Args:
                handler: Event handler function to register

            Returns:
                The same handler function unchanged
            """
            deps = None
            if depends_on is not None:
                deps = [depends_on] if isinstance(depends_on, Depends) else depends_on

            self._register_handler(event_type, handler, dependencies=deps)
            return handler

        return decorator

    def set_runtime_state(self, state: RuntimeState) -> None:
        """Set the RuntimeState that will be passed to event handlers."""
        with self._instance_lock:
            self._runtime_state = state
            self._registered_entity_ids = {id(e) for e in state.root}

    @property
    def runtime_state(self) -> RuntimeState | None:
        """The RuntimeState currently attached to the bus, if any."""
        return self._runtime_state

    @property
    def _runtime_state(self) -> RuntimeState | None:
        return _runtime_state_var.get()

    @_runtime_state.setter
    def _runtime_state(self, value: RuntimeState | None) -> None:
        _runtime_state_var.set(value)

    @property
    def _registered_entity_ids(self) -> set[int]:
        ids = _registered_entity_ids_var.get()
        if ids is None:
            ids = set()
            _registered_entity_ids_var.set(ids)
        return ids

    @_registered_entity_ids.setter
    def _registered_entity_ids(self, value: set[int]) -> None:
        _registered_entity_ids_var.set(value)

    def reset_runtime_state(self) -> None:
        """Detach the RuntimeState and clear the entity registry."""
        self._runtime_state = None
        self._registered_entity_ids = set()
        _active_crew_var.set(None)

    def _enter_crew_scope(self, crew: Crew) -> contextvars.Token[Crew | None]:
        """Bind *crew* as the active crew for the current execution context."""
        return _active_crew_var.set(crew)

    def _exit_crew_scope(self, token: contextvars.Token[Crew | None]) -> None:
        """Restore the previous active crew for the current execution context."""
        _active_crew_var.reset(token)

    def _enter_runtime_scope(self, *, fresh: bool = False) -> bool:
        """Enter a runtime scope, creating its RuntimeState if outermost.

        Args:
            fresh: When this is the outermost scope, start from a new state
                even if one was created outside any scope (for example by
                entity registration at construction time).

        Returns:
            Whether this is the outermost scope.
        """
        depth = _runtime_scope_depth.get()
        _runtime_scope_depth.set(depth + 1)
        if depth != 0:
            return False
        if fresh or _runtime_state_var.get() is None:
            from crewai import RuntimeState

            if RuntimeState is not None:
                _runtime_state_var.set(RuntimeState(root=[]))
            _registered_entity_ids_var.set(set())
        return True

    def _exit_runtime_scope(self, outermost: bool) -> None:
        depth = _runtime_scope_depth.get()
        _runtime_scope_depth.set(depth - 1 if depth > 0 else 0)
        if outermost:
            _runtime_state_var.set(None)
            _registered_entity_ids_var.set(None)

    def register_entity(self, entity: Any) -> None:
        """Add an entity to the RuntimeState, creating it if needed.

        Agents that belong to an already-registered Crew are tracked
        but not appended to root, since they are serialized as part
        of the Crew's agents list.
        """
        eid = id(entity)
        if eid in self._registered_entity_ids:
            return
        with self._instance_lock:
            if eid in self._registered_entity_ids:
                return
            self._registered_entity_ids.add(eid)
            if getattr(entity, "entity_type", None) == "agent":
                active_crew = _active_crew_var.get()
                if (
                    active_crew is not None
                    and id(active_crew) in self._registered_entity_ids
                    and _crew_owns_agent(active_crew, entity)
                ):
                    return
                crew = getattr(entity, "crew", None)
                if crew is not None and id(crew) in self._registered_entity_ids:
                    return
                if self._runtime_state is not None and any(
                    getattr(root_entity, "entity_type", None) == "crew"
                    and _crew_owns_agent(root_entity, entity)
                    for root_entity in tuple(self._runtime_state.root)
                ):
                    return
            if self._runtime_state is None:
                from crewai import RuntimeState

                if RuntimeState is None:
                    logger.warning(
                        "RuntimeState unavailable; skipping entity registration."
                    )
                    return
                self._runtime_state = RuntimeState(root=[entity])
            else:
                self._runtime_state.root.append(entity)

    def off(
        self,
        event_type: type[BaseEvent],
        handler: Callable[..., Any],
    ) -> None:
        """Unregister an event handler for a specific event type.

        Args:
            event_type: The event class to stop listening for
            handler: The handler function to unregister
        """
        with self._rwlock.w_locked():
            if event_type in self._sync_handlers:
                existing_sync = self._sync_handlers[event_type]
                if handler in existing_sync:
                    self._sync_handlers[event_type] = existing_sync - {handler}
                    if not self._sync_handlers[event_type]:
                        del self._sync_handlers[event_type]

            if event_type in self._async_handlers:
                existing_async = self._async_handlers[event_type]
                if handler in existing_async:
                    self._async_handlers[event_type] = existing_async - {handler}
                    if not self._async_handlers[event_type]:
                        del self._async_handlers[event_type]

            if event_type in self._inline_handlers:
                existing_inline = self._inline_handlers[event_type]
                if handler in existing_inline:
                    self._inline_handlers[event_type] = existing_inline - {handler}
                    if not self._inline_handlers[event_type]:
                        del self._inline_handlers[event_type]

            if event_type in self._handler_dependencies:
                self._handler_dependencies[event_type].pop(handler, None)
                if not self._handler_dependencies[event_type]:
                    del self._handler_dependencies[event_type]

            self._execution_plan_cache.pop(event_type, None)

    def _call_handlers(
        self,
        source: Any,
        event: BaseEvent,
        handlers: SyncHandlerSet,
        state: RuntimeState | None,
    ) -> None:
        """Call provided synchronous handlers.

        Args:
            source: The emitting object
            event: The event instance
            handlers: Frozenset of sync handlers to call
            state: The RuntimeState captured on the emitting context
        """
        errors: list[tuple[SyncHandler, Exception]] = [
            (handler, error)
            for handler in handlers
            if (error := is_call_handler_safe(handler, source, event, state))
            is not None
        ]

        if errors:
            for handler, error in errors:
                self._console.print(
                    f"[CrewAIEventsBus] Sync handler error in {handler.__name__}: {error}"
                )

    async def _acall_handlers(
        self,
        source: Any,
        event: BaseEvent,
        handlers: AsyncHandlerSet,
        state: RuntimeState | None,
    ) -> None:
        """Asynchronously call provided async handlers.

        Args:
            source: The object that emitted the event
            event: The event instance
            handlers: Frozenset of async handlers to call
            state: The RuntimeState captured on the emitting context
        """

        async def _call(handler: AsyncHandler) -> Any:
            if _get_param_count(handler) >= 3:
                return await handler(source, event, state)  # type: ignore[call-arg]
            return await handler(source, event)  # type: ignore[call-arg]

        coros = [_call(handler) for handler in handlers]
        results = await asyncio.gather(*coros, return_exceptions=True)
        for handler, result in zip(handlers, results, strict=False):
            if isinstance(result, Exception):
                self._console.print(
                    f"[CrewAIEventsBus] Async handler error in {getattr(handler, '__name__', handler)}: {result}"
                )

    async def _emit_with_dependencies(
        self, source: Any, event: BaseEvent, state: RuntimeState | None
    ) -> None:
        """Emit an event with dependency-aware handler execution.

        Handlers are grouped into execution levels based on their dependencies.
        Within each level, async handlers run concurrently while sync handlers
        run sequentially (or in thread pool). Each level completes before the
        next level starts.

        Uses a cached execution plan for performance. The plan is built once
        per event type and cached until handlers are modified.

        Args:
            source: The emitting object
            event: The event instance to emit
        """
        event_type = type(event)

        with self._rwlock.r_locked():
            if self._shutting_down:
                return
            cached_plan = self._execution_plan_cache.get(event_type)
            if cached_plan is not None:
                sync_handlers = self._sync_handlers.get(event_type, frozenset())
                async_handlers = self._async_handlers.get(event_type, frozenset())

        if cached_plan is None:
            with self._rwlock.w_locked():
                if self._shutting_down:
                    return
                cached_plan = self._execution_plan_cache.get(event_type)
                if cached_plan is None:
                    sync_handlers = self._sync_handlers.get(event_type, frozenset())
                    async_handlers = self._async_handlers.get(event_type, frozenset())
                    dependencies = dict(self._handler_dependencies.get(event_type, {}))
                    all_handlers = list(sync_handlers | async_handlers)

                    if not all_handlers:
                        return

                    cached_plan = build_execution_plan(all_handlers, dependencies)
                    self._execution_plan_cache[event_type] = cached_plan
                else:
                    sync_handlers = self._sync_handlers.get(event_type, frozenset())
                    async_handlers = self._async_handlers.get(event_type, frozenset())

        for level in cached_plan:
            level_sync = frozenset(h for h in level if h in sync_handlers)
            level_async = frozenset(h for h in level if h in async_handlers)

            if level_sync:
                if event_type is LLMStreamChunkEvent:
                    self._call_handlers(source, event, level_sync, state)
                else:
                    ctx = contextvars.copy_context()
                    future = self._sync_executor.submit(
                        ctx.run, self._call_handlers, source, event, level_sync, state
                    )
                    await asyncio.get_running_loop().run_in_executor(
                        None, future.result
                    )

            if level_async:
                await self._acall_handlers(source, event, level_async, state)

    def _register_source(self, source: Any) -> None:
        """Register the source entity in RuntimeState if applicable."""
        if (
            getattr(source, "entity_type", None) in ("flow", "crew", "agent")
            and id(source) not in self._registered_entity_ids
        ):
            self.register_entity(source)

    def _record_event(self, event: BaseEvent) -> None:
        """Add an event to the RuntimeState event record."""
        if self._runtime_state is not None:
            self._runtime_state.event_record.add(event)

    def _prepare_event(self, source: Any, event: BaseEvent) -> None:
        """Register source, set scope/sequence metadata, and record the event.

        This method mutates ContextVar state (scope stack, last_event_id)
        and must only be called from synchronous emit paths.
        """
        self._register_source(source)

        event.previous_event_id = get_last_event_id()
        event.triggered_by_event_id = get_triggering_event_id()
        event.emission_sequence = get_next_emission_sequence()
        if event.parent_event_id is None:
            event_type_name = event.type
            if event_type_name in SCOPE_ENDING_EVENTS:
                event.parent_event_id = get_enclosing_parent_id()
                popped = pop_event_scope()
                if popped is None:
                    handle_empty_pop(event_type_name)
                else:
                    popped_event_id, popped_type = popped
                    event.started_event_id = popped_event_id
                    expected_start = VALID_EVENT_PAIRS.get(event_type_name)
                    if expected_start and popped_type and popped_type != expected_start:
                        handle_mismatch(event_type_name, popped_type, expected_start)
            elif event_type_name in SCOPE_STARTING_EVENTS:
                event.parent_event_id = get_current_parent_id()
                push_event_scope(event.event_id, event_type_name)
            else:
                event.parent_event_id = get_current_parent_id()

        set_last_event_id(event.event_id)

        publish_stream_event(source, event)
        self._record_event(event)

    def emit(self, source: Any, event: BaseEvent) -> Future[None] | None:
        """Emit an event to all registered handlers.

        If handlers have dependencies (registered with depends_on), they execute
        in dependency order. Otherwise, handlers execute as before (sync in thread
        pool, async fire-and-forget).

        Stream chunk events always execute synchronously to preserve ordering.

        Args:
            source: The emitting object
            event: The event instance to emit

        Returns:
            Future that completes when handlers finish. Returns:
            - Future for sync-only handlers (ThreadPoolExecutor future)
            - Future for async handlers or mixed handlers (asyncio future)
            - Future for dependency-managed handlers (asyncio future)
            - None if no handlers or sync stream chunk events

        Example:
            >>> future = crewai_event_bus.emit(source, event)
            >>> if future:
            ...     await asyncio.wrap_future(future)  # In async test
            ...     # or future.result(timeout=5.0) in sync code
        """
        self._prepare_event(source, event)

        event_type = type(event)

        with self._rwlock.r_locked():
            if self._shutting_down:
                self._console.print(
                    "[CrewAIEventsBus] Warning: Attempted to emit event during shutdown. Ignoring."
                )
                return None
            has_dependencies = event_type in self._handler_dependencies
            sync_handlers = self._sync_handlers.get(event_type, frozenset())
            async_handlers = self._async_handlers.get(event_type, frozenset())
            inline_handlers = self._inline_handlers.get(event_type, frozenset())

        state = self._runtime_state

        if inline_handlers:
            self._call_handlers(source, event, inline_handlers, state)

        if not sync_handlers and not async_handlers:
            return None

        self._ensure_executor_initialized()
        self._has_pending_events = True

        if has_dependencies:
            return self._track_future(
                asyncio.run_coroutine_threadsafe(
                    self._emit_with_dependencies(source, event, state),
                    self._loop,
                )
            )

        if sync_handlers:
            if event_type is LLMStreamChunkEvent:
                self._call_handlers(source, event, sync_handlers, state)
            else:
                ctx = contextvars.copy_context()
                sync_future = self._sync_executor.submit(
                    ctx.run, self._call_handlers, source, event, sync_handlers, state
                )
                if not async_handlers:
                    return self._track_future(sync_future)

        if async_handlers:
            return self._track_future(
                asyncio.run_coroutine_threadsafe(
                    self._acall_handlers(source, event, async_handlers, state),
                    self._loop,
                )
            )

        return None

    async def _acall_handlers_replaying(
        self,
        source: Any,
        event: BaseEvent,
        handlers: AsyncHandlerSet,
        state: RuntimeState | None,
    ) -> None:
        """Call async handlers with the replaying flag set on the loop thread."""
        token = _replaying.set(True)
        try:
            await self._acall_handlers(source, event, handlers, state)
        finally:
            _replaying.reset(token)

    async def _emit_with_dependencies_replaying(
        self, source: Any, event: BaseEvent, state: RuntimeState | None
    ) -> None:
        """Dependency-aware dispatch with the replaying flag set."""
        token = _replaying.set(True)
        try:
            await self._emit_with_dependencies(source, event, state)
        finally:
            _replaying.reset(token)

    def replay(self, source: Any, event: BaseEvent) -> Future[None] | None:
        """Dispatch a previously-recorded event without mutating its fields.

        Unlike :meth:`emit`, this does not run ``_prepare_event`` (so stored
        event ids and ``emission_sequence`` are preserved) and does not
        re-record the event. Listeners can call :func:`is_replaying` to
        opt out of side-effectful processing.

        Args:
            source: The emitting object.
            event: The previously-recorded event to dispatch.

        Returns:
            Future that completes when handlers finish, or None if no handlers.
        """
        event_type = type(event)

        with self._rwlock.r_locked():
            if self._shutting_down:
                return None
            has_dependencies = event_type in self._handler_dependencies
            sync_handlers = self._sync_handlers.get(event_type, frozenset())
            async_handlers = self._async_handlers.get(event_type, frozenset())

        if not sync_handlers and not async_handlers:
            return None

        self._ensure_executor_initialized()
        self._has_pending_events = True

        state = self._runtime_state
        token = _replaying.set(True)
        try:
            if has_dependencies:
                return self._track_future(
                    asyncio.run_coroutine_threadsafe(
                        self._emit_with_dependencies_replaying(source, event, state),
                        self._loop,
                    )
                )

            if sync_handlers:
                ctx = contextvars.copy_context()
                sync_future = self._sync_executor.submit(
                    ctx.run, self._call_handlers, source, event, sync_handlers, state
                )
                self._track_future(sync_future)
                if not async_handlers:
                    return sync_future

            return self._track_future(
                asyncio.run_coroutine_threadsafe(
                    self._acall_handlers_replaying(
                        source, event, async_handlers, state
                    ),
                    self._loop,
                )
            )
        finally:
            _replaying.reset(token)

    def flush(self, timeout: float | None = 30.0) -> bool:
        """Block until all pending event handlers complete.

        This method waits for all futures from previously emitted events to
        finish executing. Useful at the end of operations (like kickoff) to
        ensure all event handlers have completed before returning.

        Args:
            timeout: Maximum time in seconds to wait for handlers to complete.
                    Defaults to 30 seconds. Pass None to wait indefinitely.

        Returns:
            True if all handlers completed, False if timeout occurred.
        """
        if not self._has_pending_events:
            return True

        with self._futures_lock:
            futures_to_wait = list(self._pending_futures)

        if not futures_to_wait:
            return True

        from concurrent.futures import wait as wait_futures

        done, not_done = wait_futures(futures_to_wait, timeout=timeout)

        errors = [
            future.exception() for future in done if future.exception() is not None
        ]
        for error in errors:
            self._console.print(
                f"[CrewAIEventsBus] Handler exception during flush: {error}"
            )

        return len(not_done) == 0

    async def aemit(self, source: Any, event: BaseEvent) -> None:
        """Asynchronously emit an event to registered async handlers.

        Only processes async handlers. Use in async contexts.

        Args:
            source: The object emitting the event
            event: The event instance to emit
        """
        self._prepare_event(source, event)

        event_type = type(event)

        with self._rwlock.r_locked():
            if self._shutting_down:
                self._console.print(
                    "[CrewAIEventsBus] Warning: Attempted to emit event during shutdown. Ignoring."
                )
                return
            async_handlers = self._async_handlers.get(event_type, frozenset())

        if async_handlers:
            await self._acall_handlers(
                source, event, async_handlers, self._runtime_state
            )

    def register_handler(
        self,
        event_type: type[BaseEvent],
        handler: SyncHandler | AsyncHandler,
    ) -> None:
        """Register an event handler for a specific event type.

        Args:
            event_type: The event class to listen for
            handler: The handler function to register
        """
        self._register_handler(event_type, handler)

    def validate_dependencies(self) -> None:
        """Validate all registered handler dependencies.

        Attempts to build execution plans for all event types with dependencies.
        This detects circular dependencies and cross-event-type dependencies
        before events are emitted.

        Raises:
            CircularDependencyError: If circular dependencies or unresolved
                dependencies (e.g., cross-event-type) are detected
        """
        with self._rwlock.r_locked():
            for event_type in self._handler_dependencies:
                sync_handlers = self._sync_handlers.get(event_type, frozenset())
                async_handlers = self._async_handlers.get(event_type, frozenset())
                dependencies = dict(self._handler_dependencies.get(event_type, {}))
                all_handlers = list(sync_handlers | async_handlers)

                if all_handlers and dependencies:
                    build_execution_plan(all_handlers, dependencies)

    @contextmanager
    def scoped_handlers(self) -> Generator[None, Any, None]:
        """Context manager for temporary event handling scope.

        Useful for testing or temporary event handling. All handlers registered
        within this context are cleared when the context exits.

        Example:
            >>> from crewai.events.event_bus import crewai_event_bus
            >>> from crewai.events.event_types import CrewKickoffStartedEvent
            >>> with crewai_event_bus.scoped_handlers():
            ...
            ...     @crewai_event_bus.on(CrewKickoffStartedEvent)
            ...     def temp_handler(source, event):
            ...         print("Temporary handler")
            ...
            ...     # Do stuff...
            ... # Handlers are cleared after the context
        """
        with self._rwlock.r_locked():
            saved_sync: dict[type[BaseEvent], frozenset[SyncHandler]] = dict(
                self._sync_handlers
            )
            saved_async: dict[type[BaseEvent], frozenset[AsyncHandler]] = dict(
                self._async_handlers
            )
            saved_deps: dict[type[BaseEvent], dict[Handler, list[Depends[Any]]]] = {
                event_type: dict(handlers)
                for event_type, handlers in self._handler_dependencies.items()
            }

        for event_type, sync_handlers in saved_sync.items():
            for sync_handler in sync_handlers:
                self.off(event_type, sync_handler)

        for event_type, async_handlers in saved_async.items():
            for async_handler in async_handlers:
                self.off(event_type, async_handler)

        try:
            yield
        finally:
            with self._rwlock.r_locked():
                current_sync = dict(self._sync_handlers)
                current_async = dict(self._async_handlers)

            for event_type, cur_sync in current_sync.items():
                orig_sync = saved_sync.get(event_type, frozenset())
                for new_handler in cur_sync - orig_sync:
                    self.off(event_type, new_handler)

            for event_type, cur_async in current_async.items():
                orig_async = saved_async.get(event_type, frozenset())
                for new_async_handler in cur_async - orig_async:
                    self.off(event_type, new_async_handler)

            for event_type, sync_handlers in saved_sync.items():
                for sync_handler in sync_handlers:
                    deps = saved_deps.get(event_type, {}).get(sync_handler)
                    self._register_handler(event_type, sync_handler, deps)

            for event_type, async_handlers in saved_async.items():
                for async_handler in async_handlers:
                    deps = saved_deps.get(event_type, {}).get(async_handler)
                    self._register_handler(event_type, async_handler, deps)

    def shutdown(self, wait: bool = True) -> None:
        """Gracefully shutdown the event loop and wait for all tasks to finish.

        Args:
            wait: If True, wait for all pending tasks to complete before stopping.
                  If False, cancel all pending tasks immediately.
        """
        if wait:
            self.flush()

        with self._rwlock.w_locked():
            self._shutting_down = True
            if not self._executor_initialized:
                return
            loop = getattr(self, "_loop", None)

        if loop is None or loop.is_closed():
            return

        if wait:

            async def _wait_for_all_tasks() -> None:
                tasks = {
                    t
                    for t in asyncio.all_tasks(loop)
                    if t is not asyncio.current_task()
                }
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            future = asyncio.run_coroutine_threadsafe(_wait_for_all_tasks(), loop)
            try:
                future.result()
            except Exception as e:
                self._console.print(f"[CrewAIEventsBus] Error waiting for tasks: {e}")
        else:

            def _cancel_tasks() -> None:
                for task in asyncio.all_tasks(loop):
                    if task is not asyncio.current_task():
                        task.cancel()

            loop.call_soon_threadsafe(_cancel_tasks)

        loop.call_soon_threadsafe(loop.stop)
        self._loop_thread.join()
        loop.close()
        self._sync_executor.shutdown(wait=wait)

        with self._rwlock.w_locked():
            self._sync_handlers.clear()
            self._async_handlers.clear()
            self._execution_plan_cache.clear()


crewai_event_bus: Final[CrewAIEventsBus] = CrewAIEventsBus()

atexit.register(crewai_event_bus.shutdown)
