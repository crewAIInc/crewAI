"""Event listener that writes checkpoints automatically.

Handlers are registered lazily — only when the first ``CheckpointConfig``
is resolved (i.e. an entity actually has checkpointing enabled). This
avoids per-event overhead when no entity uses checkpointing.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.crew import Crew
from crewai.events.base_events import BaseEvent
from crewai.events.event_bus import (
    CrewAIEventsBus,
    crewai_event_bus,
    get_active_crew,
    is_replaying,
)
from crewai.events.types.checkpoint_events import (
    CheckpointBaseEvent,
    CheckpointCompletedEvent,
    CheckpointFailedEvent,
    CheckpointForkBaseEvent,
    CheckpointPrunedEvent,
    CheckpointRestoreBaseEvent,
    CheckpointStartedEvent,
)
from crewai.events.types.system_events import SIGNAL_EVENT_TYPES
from crewai.flow.flow import Flow
from crewai.state.checkpoint_config import CheckpointConfig
from crewai.state.runtime import RuntimeState, _prepare_entities
from crewai.task import Task
from crewai.telemetry.telemetry import Telemetry


logger = logging.getLogger(__name__)

_handlers_registered = False
_register_lock = threading.Lock()

_SENTINEL = object()

# Per-token events that "*" skips: checkpointing every streamed token would
# write one snapshot per token. Name them in on_events to checkpoint them.
_WILDCARD_EXCLUDED_EVENTS: frozenset[str] = frozenset(
    {"llm_stream_chunk", "llm_thinking_chunk"}
)


def _ensure_handlers_registered() -> None:
    """Register checkpoint handlers on the event bus once, lazily."""
    global _handlers_registered
    _ensure_signal_handlers()
    if _handlers_registered:
        return
    with _register_lock:
        if _handlers_registered:
            return
        _register_all_handlers(crewai_event_bus)
        _handlers_registered = True


def _ensure_signal_handlers() -> None:
    """Install the handlers that emit signal events, even with telemetry off.

    The "SIGTERM" and other signal triggers need those events. Python only
    lets the main thread install signal handlers, so this is retried on
    every call until one comes from the main thread.
    """
    if threading.current_thread() is threading.main_thread():
        Telemetry().install_signal_handlers()


def _resolve(value: CheckpointConfig | bool | None) -> CheckpointConfig | None | object:
    """Coerce a checkpoint field value.

    Returns:
        CheckpointConfig — use this config.
        _SENTINEL — explicit opt-out (``False``), stop walking parents.
        None — not configured, keep walking parents.
    """
    if isinstance(value, CheckpointConfig):
        _ensure_handlers_registered()
        return value
    if value:
        _ensure_handlers_registered()
        return CheckpointConfig()
    if value is False:
        return _SENTINEL
    return None


def _crew_has_task(crew: Crew, task: Task) -> bool:
    """Return whether *task* belongs to *crew* by object identity."""
    return any(t is task for t in crew.tasks)


def _crew_has_task_id(crew: Crew, task_id: str) -> bool:
    """Return whether *crew* has a task whose id matches *task_id*."""
    return any(str(t.id) == task_id for t in crew.tasks)


def _crew_agents(crew: Crew) -> list[BaseAgent]:
    """Return every agent associated with *crew* (agents, manager, task agents)."""
    agents: list[BaseAgent] = list(crew.agents)
    if crew.manager_agent is not None:
        agents.append(crew.manager_agent)
    agents.extend(
        task.agent for task in crew.tasks if isinstance(task.agent, BaseAgent)
    )
    return agents


def _crew_has_agent(crew: Crew, agent: BaseAgent) -> bool:
    """Return whether *agent* (or a run-copy with its id) belongs to *crew*."""
    return any(a is agent or a.id == agent.id for a in _crew_agents(crew))


def _crew_for_agent(agent: BaseAgent, state: RuntimeState | None = None) -> Crew | None:
    """Find the Crew owning *agent* without relying solely on mutable ``agent.crew``.

    Concurrent crews sharing an agent overwrite ``agent.crew`` on each other,
    so prefer the crew active in this execution context, then a matching crew
    in *state*, and only fall back to ``agent.crew`` when neither matches.
    """
    active = get_active_crew()
    if isinstance(active, Crew) and _crew_has_agent(active, agent):
        return active
    if state is not None:
        for entity in reversed(tuple(state.root)):
            if isinstance(entity, Crew) and _crew_has_agent(entity, agent):
                return entity
    crew = agent.crew
    return crew if isinstance(crew, Crew) else None


def _crew_for_task(task: Task, state: RuntimeState | None = None) -> Crew | None:
    """Find the Crew owning *task* by identity, falling back to ``task.agent``."""
    active = get_active_crew()
    if isinstance(active, Crew) and _crew_has_task(active, task):
        return active
    if state is not None:
        for entity in reversed(tuple(state.root)):
            if isinstance(entity, Crew) and _crew_has_task(entity, task):
                return entity
    if isinstance(task.agent, BaseAgent):
        return _crew_for_agent(task.agent, state)
    return None


def _crew_for_task_id(
    task_id: str | None, state: RuntimeState | None = None
) -> Crew | None:
    """Find the Crew containing a task with id *task_id*."""
    if task_id is None:
        return None
    active = get_active_crew()
    if isinstance(active, Crew) and _crew_has_task_id(active, task_id):
        return active
    if state is not None:
        for entity in reversed(tuple(state.root)):
            if isinstance(entity, Crew) and _crew_has_task_id(entity, task_id):
                return entity
    return None


def _resolve_from_agent(
    agent: BaseAgent,
    state: RuntimeState | None = None,
    *,
    crew: Crew | None = None,
) -> CheckpointConfig | None:
    """Resolve a checkpoint config starting from an agent, walking to its crew."""
    result = _resolve(agent.checkpoint)
    if isinstance(result, CheckpointConfig):
        return result
    if result is _SENTINEL:
        return None
    resolved_crew = crew if crew is not None else _crew_for_agent(agent, state)
    if isinstance(resolved_crew, Crew):
        crew_result = _resolve(resolved_crew.checkpoint)
        return crew_result if isinstance(crew_result, CheckpointConfig) else None
    return None


def _find_checkpoint(
    source: Any, state: RuntimeState | None = None
) -> CheckpointConfig | None:
    """Find the CheckpointConfig for an event source.

    Walks known relationships: Task -> Agent -> Crew. Flow and Agent
    carry their own checkpoint field directly.

    A ``None`` value means "not configured, inherit from parent".
    A ``False`` value means "opt out" and stops the walk.
    """
    if isinstance(source, Flow):
        result = _resolve(source.checkpoint)
        return result if isinstance(result, CheckpointConfig) else None
    if isinstance(source, Crew):
        result = _resolve(source.checkpoint)
        return result if isinstance(result, CheckpointConfig) else None
    if isinstance(source, BaseAgent):
        return _resolve_from_agent(source, state)
    if isinstance(source, Task):
        crew = _crew_for_task(source, state)
        agent = source.agent
        if isinstance(agent, BaseAgent):
            return _resolve_from_agent(agent, state, crew=crew)
        if isinstance(crew, Crew):
            crew_result = _resolve(crew.checkpoint)
            return crew_result if isinstance(crew_result, CheckpointConfig) else None
        return None
    return None


def _owning_entity(
    source: Any,
    state: RuntimeState | None = None,
    event: BaseEvent | None = None,
) -> Any:
    """Return the Flow, Crew or standalone Agent an event source belongs to."""
    if isinstance(source, Task):
        crew = _crew_for_task(source, state)
        if crew is not None:
            return crew
        return source.agent if isinstance(source.agent, BaseAgent) else source
    if isinstance(source, BaseAgent):
        crew = _crew_for_agent(source, state)
        if crew is not None:
            return crew
        return source
    if _is_checkpoint_owner(source):
        return source
    crew = _crew_for_task_id(event.task_id if event is not None else None, state)
    agent = getattr(source, "agent", None)
    if not isinstance(agent, BaseAgent):
        agent = _agent_by_id(state, event.agent_id if event is not None else None)
    if crew is None and agent is not None:
        crew = _crew_for_agent(agent, state)
    if crew is not None:
        return crew
    return agent if agent is not None else source


def _do_checkpoint(
    state: RuntimeState,
    cfg: CheckpointConfig,
    event: BaseEvent | None = None,
    source: Any = None,
) -> None:
    """Write a checkpoint and prune old ones if configured.

    The position in ``state.root`` of the entity ``source`` belongs to is
    saved as ``source_entity_index``, so a restore picks the entity that
    wrote the checkpoint rather than the first one of its type.
    """
    provider_name: str = type(cfg.provider).__name__
    trigger: str | None = event.type if event is not None else None
    context: dict[str, Any] = {
        "task_id": event.task_id if event is not None else None,
        "task_name": event.task_name if event is not None else None,
        "agent_id": event.agent_id if event is not None else None,
        "agent_role": event.agent_role if event is not None else None,
    }

    parent_id_snapshot: str | None = state._parent_id
    branch_snapshot: str = state._branch

    crewai_event_bus.emit(
        cfg,
        CheckpointStartedEvent(
            location=cfg.location,
            provider=provider_name,
            trigger=trigger,
            branch=branch_snapshot,
            parent_id=parent_id_snapshot,
            **context,
        ),
    )

    start: float = time.perf_counter()
    try:
        _prepare_entities(state.root)
        payload = state.model_dump(mode="json")
        if event is not None:
            payload["trigger"] = event.type
        owner = _owning_entity(source, state, event)
        for index, entity in enumerate(tuple(state.root)):
            if entity is owner:
                payload["source_entity_index"] = index
                break
        data = json.dumps(payload)
        location = cfg.provider.checkpoint(
            data,
            cfg.location,
            parent_id=parent_id_snapshot,
            branch=branch_snapshot,
        )
        state._chain_lineage(cfg.provider, location)
        checkpoint_id: str = cfg.provider.extract_id(location)
    except Exception as exc:
        crewai_event_bus.emit(
            cfg,
            CheckpointFailedEvent(
                location=cfg.location,
                provider=provider_name,
                trigger=trigger,
                branch=branch_snapshot,
                parent_id=parent_id_snapshot,
                error=str(exc),
                **context,
            ),
        )
        raise

    duration_ms: float = (time.perf_counter() - start) * 1000.0
    msg: str = (
        f"Checkpoint saved. Resume with: crewai checkpoint resume {checkpoint_id}"
    )
    logger.info(msg)

    crewai_event_bus.emit(
        cfg,
        CheckpointCompletedEvent(
            location=location,
            provider=provider_name,
            trigger=trigger,
            branch=branch_snapshot,
            parent_id=parent_id_snapshot,
            checkpoint_id=checkpoint_id,
            duration_ms=duration_ms,
            **context,
        ),
    )

    if cfg.max_checkpoints is not None:
        try:
            removed_count: int = cfg.provider.prune(
                cfg.location, cfg.max_checkpoints, branch=branch_snapshot
            )
        except Exception:
            logger.warning(
                "Checkpoint prune failed for %s (branch=%s)",
                cfg.location,
                branch_snapshot,
                exc_info=True,
            )
            return
        crewai_event_bus.emit(
            cfg,
            CheckpointPrunedEvent(
                location=cfg.location,
                provider=provider_name,
                trigger=trigger,
                branch=branch_snapshot,
                parent_id=parent_id_snapshot,
                removed_count=removed_count,
                max_checkpoints=cfg.max_checkpoints,
                **context,
            ),
        )


def _is_checkpoint_owner(source: Any) -> bool:
    """Whether *source* carries its own checkpoint setting.

    Internal flows such as the agent executor do not; their events belong to
    the agent they run for.
    """
    if isinstance(source, Flow):
        return not getattr(type(source), "is_crewai_internal", False)
    return isinstance(source, (Crew, BaseAgent, Task))


def _agent_by_id(state: RuntimeState | None, agent_id: str | None) -> BaseAgent | None:
    """Find an agent in *state* by id, including agents inside crews."""
    if agent_id is None:
        return None
    active = get_active_crew()
    if isinstance(active, Crew):
        for agent in _crew_agents(active):
            if str(agent.id) == agent_id:
                return agent
    if state is None:
        return None
    for entity in tuple(state.root):
        agents: list[Any] = [entity]
        if isinstance(entity, Crew):
            agents = _crew_agents(entity)
        for agent in agents:
            if isinstance(agent, BaseAgent) and str(agent.id) == agent_id:
                return agent
    return None


def _find_event_checkpoint(
    source: Any, event: BaseEvent, state: RuntimeState | None
) -> CheckpointConfig | None:
    """Find the CheckpointConfig that governs *event*.

    Events from tools, LLMs and the agent executor are emitted by objects
    without a checkpoint setting, so they resolve through the agent they
    were emitted for: the source's ``agent`` or the event's ``agent_id``.
    """
    if _is_checkpoint_owner(source):
        return _find_checkpoint(source, state)
    agent = getattr(source, "agent", None)
    if not isinstance(agent, BaseAgent):
        agent = _agent_by_id(state, event.agent_id)
    crew = _crew_for_task_id(event.task_id, state)
    if crew is None and agent is not None:
        crew = _crew_for_agent(agent, state)
    if agent is not None:
        return _resolve_from_agent(agent, state, crew=crew)
    if crew is not None:
        crew_result = _resolve(crew.checkpoint)
        return crew_result if isinstance(crew_result, CheckpointConfig) else None
    return None


def _should_checkpoint(
    source: Any, event: BaseEvent, state: RuntimeState | None = None
) -> CheckpointConfig | None:
    """Return the CheckpointConfig if this event should trigger a checkpoint."""
    cfg = _find_event_checkpoint(source, event, state)
    if cfg is None:
        return None
    if event.type in cfg.trigger_events:
        return cfg
    if cfg.trigger_all and event.type not in _WILDCARD_EXCLUDED_EVENTS:
        return cfg
    return None


def _signal_checkpoint(
    state: RuntimeState | None, event: BaseEvent
) -> tuple[Any, CheckpointConfig] | None:
    """Find the running entity whose config checkpoints on a signal event.

    Signal events come from the process signal handler, not from an entity,
    so the config is looked up on the entities in the runtime state, most
    recently started first.
    """
    if state is None:
        return None
    for entity in reversed(tuple(state.root)):
        cfg = _should_checkpoint(entity, event, state)
        if cfg is not None:
            return entity, cfg
    return None


def _on_any_event(source: Any, event: BaseEvent, state: Any) -> None:
    """Sync handler registered on every event class."""
    if is_replaying():
        return
    if isinstance(
        event,
        (CheckpointBaseEvent, CheckpointForkBaseEvent, CheckpointRestoreBaseEvent),
    ):
        return
    if not isinstance(state, RuntimeState):
        return
    cfg = _should_checkpoint(source, event, state)
    if cfg is None and isinstance(event, SIGNAL_EVENT_TYPES):
        found = _signal_checkpoint(state, event)
        if found is not None:
            source, cfg = found
    if cfg is None:
        return
    try:
        with state.write_lock:
            _do_checkpoint(state, cfg, event, source)
    except Exception:
        logger.warning("Auto-checkpoint failed for event %s", event.type, exc_info=True)


def _register_all_handlers(event_bus: CrewAIEventsBus) -> None:
    """Register the checkpoint handler on all known event classes.

    The handler runs inline on the emitting thread, so each checkpoint
    captures entity state as it was when its event fired. Writes to one
    ``RuntimeState`` are serialized by its write lock, which keeps the
    parent-id chain linear when events fire from several threads.
    """
    seen: set[type] = set()

    def _collect(cls: type[BaseEvent]) -> None:
        subclasses: list[type[BaseEvent]] = cls.__subclasses__()
        for sub in subclasses:
            if sub not in seen:
                seen.add(sub)
                type_field = sub.model_fields.get("type")
                if (
                    type_field
                    and type_field.default
                    and type_field.default != "base_event"
                ):
                    event_bus._register_inline_handler(sub, _on_any_event)
                _collect(sub)

    _collect(BaseEvent)
