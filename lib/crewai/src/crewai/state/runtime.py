"""Unified runtime state for crewAI.

``RuntimeState`` is a ``RootModel`` whose ``model_dump_json()`` produces a
complete, self-contained snapshot of every active entity in the program.

The ``Entity`` type is resolved at import time in ``crewai/__init__.py``
via ``RuntimeState.model_rebuild()``.
"""

from __future__ import annotations

import contextvars
import logging
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any, cast
import uuid

from crewai_core.version import get_crewai_version
from packaging.version import Version
from pydantic import (
    ModelWrapValidatorHandler,
    PrivateAttr,
    RootModel,
    model_serializer,
    model_validator,
)

from crewai.context import capture_execution_context
from crewai.events.event_bus import _replaying, checkpoint_restore_scope, crewai_event_bus
from crewai.events.types.checkpoint_events import (
    CheckpointCompletedEvent,
    CheckpointFailedEvent,
    CheckpointForkCompletedEvent,
    CheckpointForkStartedEvent,
    CheckpointRestoreCompletedEvent,
    CheckpointRestoreFailedEvent,
    CheckpointRestoreStartedEvent,
    CheckpointStartedEvent,
)
from crewai.state.checkpoint_config import (
    RESTORED_CONFIGS_CONTEXT_KEY,
    CheckpointConfig,
)
from crewai.state.event_record import EventRecord
from crewai.state.provider.core import BaseProvider
from crewai.state.provider.json_provider import JsonProvider
from crewai.state.provider.sqlite_provider import SqliteProvider
from crewai.utilities.saved_credentials import checkpoint_credentials


logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from crewai import Entity
    from crewai.crew import Crew


def _sync_checkpoint_fields(entity: object) -> None:
    """Copy private runtime attrs into checkpoint fields before serializing.

    Args:
        entity: The entity whose private runtime attributes will be
            copied into its public checkpoint fields.
    """
    from crewai.agents.agent_builder.base_agent import BaseAgent
    from crewai.crew import Crew
    from crewai.flow.flow import Flow

    if isinstance(entity, BaseAgent):
        entity.checkpoint_kickoff_event_id = entity._kickoff_event_id
        entity.checkpoint_executor_state = _in_flight_executor_state(entity)
    if isinstance(entity, Flow):
        entity.checkpoint_completed_methods = (
            set(entity._completed_methods) if entity._completed_methods else None
        )
        entity.checkpoint_method_outputs = (
            list(entity._method_outputs) if entity._method_outputs else None
        )
        entity.checkpoint_method_counts = (
            {str(k): v for k, v in entity._method_execution_counts.items()}
            if entity._method_execution_counts
            else None
        )
        entity.checkpoint_state = (
            entity._copy_and_serialize_state() if entity._state is not None else None
        )
    if isinstance(entity, Crew):
        entity.checkpoint_inputs = entity._inputs
        entity.checkpoint_train = entity._train
        entity.checkpoint_kickoff_event_id = entity._kickoff_event_id
        for task in entity.tasks:
            task.checkpoint_original_description = task._original_description
            task.checkpoint_original_expected_output = task._original_expected_output
            # Never None, so that None marks a checkpoint from before the field.
            task.checkpoint_input_description = (
                task.description
                if task._input_description is None
                else task._input_description
            )


def _in_flight_executor_state(agent: object) -> dict[str, Any] | None:
    """Return the state of an agent's standalone kickoff while it is running.

    Args:
        agent: The agent whose kickoff executor to read.

    Returns:
        The executor's serialized state, or None when no kickoff is running,
        its messages are not set up yet, or it has already finished.
    """
    executor = getattr(agent, "_kickoff_executor", None)
    if executor is None:
        return None
    state = executor.state
    if state.is_finished or not state.messages:
        return None
    return cast(dict[str, Any], executor._copy_and_serialize_state())


def _migrate(data: dict[str, Any]) -> dict[str, Any]:
    """Apply version-based migrations to checkpoint data.

    Each block handles checkpoints older than a specific version,
    transforming them forward to the current format. Blocks run in
    version order so migrations compose.

    Args:
        data: The raw deserialized checkpoint dict.

    Returns:
        The migrated checkpoint dict.

    Raises:
        ValueError: If the checkpoint was written by a newer crewAI release.
    """
    raw = data.get("crewai_version")
    current = Version(get_crewai_version())
    stored = Version(raw) if isinstance(raw, str) and raw else Version("0.0.0")

    if stored.release > current.release:
        raise ValueError(
            f"Checkpoint was written by crewAI {stored}, newer than the "
            f"installed {current}. Upgrade crewAI to restore it; an older "
            "version can silently drop state it does not know about."
        )

    if raw is None:
        logger.warning("Checkpoint has no crewai_version — treating as 0.0.0")
    elif stored != current:
        logger.debug(
            "Migrating checkpoint from crewAI %s to %s",
            stored,
            current,
        )

    if stored < Version("1.14.6"):
        for entity in data.get("entities") or []:
            _backfill_discriminators(entity)

    return data


def _backfill_memory_kind(value: Any) -> None:
    """Infer ``memory_kind`` from structural fields on legacy memory dicts."""
    if not isinstance(value, dict) or "memory_kind" in value:
        return
    if "scopes" in value:
        value["memory_kind"] = "slice"
    elif "root_path" in value:
        value["memory_kind"] = "scope"
    else:
        value["memory_kind"] = "memory"


def _backfill_source_type(source: Any) -> None:
    """Infer ``source_type`` for legacy knowledge source dicts when possible.

    Only StringKnowledgeSource is reliably inferrable: it stores ``content``
    as a plain string. File-based sources (CSV/PDF/Excel/JSON/docling) also
    have a ``content`` field but populate it with dicts/lists, so we leave
    those untagged and let downstream validation surface a clear error.
    """
    if not isinstance(source, dict) or "source_type" in source:
        return
    if isinstance(source.get("content"), str):
        source["source_type"] = "string"
        return
    raise ValueError(
        "Legacy knowledge source is missing 'source_type' and could not be "
        "inferred during migration. Re-checkpoint after upgrading to 1.14.6+."
    )


def _backfill_sources_on(container: Any) -> None:
    """Apply source_type backfill to ``sources`` and ``knowledge_sources`` lists."""
    if not isinstance(container, dict):
        return
    for key in ("sources", "knowledge_sources"):
        for src in container.get(key) or []:
            _backfill_source_type(src)


def _backfill_discriminators(entity: Any) -> None:
    """Walk an entity dict and backfill discriminator fields added in 1.14.6."""
    if not isinstance(entity, dict):
        return
    _backfill_memory_kind(entity.get("memory"))
    _backfill_sources_on(entity)
    _backfill_sources_on(entity.get("knowledge"))
    for agent in entity.get("agents") or []:
        if not isinstance(agent, dict):
            continue
        _backfill_memory_kind(agent.get("memory"))
        _backfill_sources_on(agent)
        _backfill_sources_on(agent.get("knowledge"))


class RuntimeState(RootModel):  # type: ignore[type-arg]
    root: list[Entity]
    _provider: BaseProvider = PrivateAttr(default_factory=JsonProvider)
    _event_record: EventRecord = PrivateAttr(default_factory=EventRecord)
    _checkpoint_id: str | None = PrivateAttr(default=None)
    _parent_id: str | None = PrivateAttr(default=None)
    _branch: str = PrivateAttr(default="main")
    _write_lock: threading.RLock = PrivateAttr(default_factory=threading.RLock)
    _written_by: Version = PrivateAttr(
        default_factory=lambda: Version(get_crewai_version())
    )
    _source_entity_index: int | None = PrivateAttr(default=None)

    @property
    def write_lock(self) -> threading.RLock:
        """Lock held while a checkpoint is serialized and written.

        Holding it keeps lineage linear: each write reads the parent id the
        previous write set.
        """
        return self._write_lock

    @property
    def event_record(self) -> EventRecord:
        """The execution event record."""
        return self._event_record

    def _check_agent_settings(self, crew: Crew) -> None:
        """Refuse a crew whose agents may have lost a tool approval.

        Through 1.15.54 a crew's checkpoint left out every setting that ``Agent``
        adds to ``BaseAgent``. ``tools_requiring_approval`` came in 1.15.48, and a
        restored crew usually runs at once, so a warning would come too late.
        """
        agents = [crew.manager_agent, *crew.agents, *(t.agent for t in crew.tasks)]
        lost = [
            agent
            for agent in agents
            if agent and "tools_requiring_approval" not in agent.model_fields_set
        ]
        if not lost or self._written_by > Version("1.15.54"):
            return
        has_tools = any(task.tools for task in crew.tasks) or any(
            agent.tools or agent.mcps or agent.apps for agent in lost
        )
        if has_tools and self._written_by >= Version("1.15.48"):
            raise ValueError(
                f"This checkpoint was written by crewAI {self._written_by}, which did "
                "not save which tools of a crew need approval, so resuming it could "
                "run one without asking. Run the crew again from the start."
            )
        logger.warning(
            "This checkpoint was written by crewAI %s, which did not save every "
            "setting of a crew's agents. The crew resumes without their guardrail, "
            "planning_config and other settings.",
            self._written_by,
        )

    def _entity_to_restore(self, entity_type: type[Any]) -> Any:
        """Return the entity of ``entity_type`` a restore should resume.

        That is the entity that wrote the checkpoint when it is of that type,
        otherwise the first one. Inside a Flow every crew and agent shares
        one state, so the first is often one that has already finished.
        """
        index = self._source_entity_index
        if index is not None and 0 <= index < len(self.root):
            entity = self.root[index]
            if isinstance(entity, entity_type):
                return entity
        return next((e for e in self.root if isinstance(e, entity_type)), None)

    @model_serializer(mode="plain")
    def _serialize(self) -> dict[str, Any]:
        with checkpoint_credentials():
            entities = [e.model_dump(mode="json") for e in self.root]
        return {
            "crewai_version": get_crewai_version(),
            "parent_id": self._parent_id,
            "branch": self._branch,
            "entities": entities,
            "event_record": self._event_record.model_dump(mode="json"),
        }

    @model_validator(mode="wrap")
    @classmethod
    def _deserialize(
        cls, data: Any, handler: ModelWrapValidatorHandler[RuntimeState]
    ) -> RuntimeState:
        if isinstance(data, dict) and "entities" in data:
            data = _migrate(data)
            record_data = data.get("event_record")
            # Rebuilding entities from a checkpoint payload emits lifecycle
            # events before their checkpoint fields are applied; the restore
            # scope keeps side-effecting listeners (auto-checkpoint) from
            # acting on the half-restored entities.
            with checkpoint_restore_scope():
                state = handler(data["entities"])
            if record_data:
                state._event_record = EventRecord.model_validate(record_data)
            state._written_by = Version(data.get("crewai_version") or "0.0.0")
            state._parent_id = data.get("parent_id")
            state._branch = data.get("branch", "main")
            state._source_entity_index = data.get("source_entity_index")
            return state
        return handler(data)

    def _chain_lineage(self, provider: BaseProvider, location: str) -> None:
        """Update lineage fields after a successful checkpoint write.

        Sets ``_checkpoint_id`` and ``_parent_id`` so the next write
        records the correct parent in the lineage chain.

        Args:
            provider: The provider that performed the write.
            location: The location string returned by the provider.
        """
        self._checkpoint_id = provider.extract_id(location)
        self._parent_id = self._checkpoint_id

    def continue_lineage_from(self, other: RuntimeState) -> None:
        """Chain this state's next checkpoint onto *other*'s last one.

        Args:
            other: A restored state whose checkpoint the next write should
                name as its parent, on the same branch.
        """
        self._checkpoint_id = other._checkpoint_id
        self._parent_id = other._parent_id
        self._branch = other._branch

    def _begin_checkpoint(self, location: str) -> tuple[str, str | None, str, float]:
        """Emit the start event and return the invariant context for a checkpoint."""
        provider_name: str = type(self._provider).__name__
        parent_id_snapshot: str | None = self._parent_id
        branch_snapshot: str = self._branch
        crewai_event_bus.emit(
            self,
            CheckpointStartedEvent(
                location=location,
                provider=provider_name,
                branch=branch_snapshot,
                parent_id=parent_id_snapshot,
            ),
        )
        return provider_name, parent_id_snapshot, branch_snapshot, time.perf_counter()

    def _emit_checkpoint_failed(
        self,
        location: str,
        provider_name: str,
        branch_snapshot: str,
        parent_id_snapshot: str | None,
        exc: Exception,
    ) -> None:
        """Emit the failure event for a checkpoint write."""
        crewai_event_bus.emit(
            self,
            CheckpointFailedEvent(
                location=location,
                provider=provider_name,
                branch=branch_snapshot,
                parent_id=parent_id_snapshot,
                error=str(exc),
            ),
        )

    def _emit_checkpoint_completed(
        self,
        result: str,
        provider_name: str,
        branch_snapshot: str,
        parent_id_snapshot: str | None,
        start: float,
    ) -> None:
        """Emit the completion event for a successful checkpoint write."""
        crewai_event_bus.emit(
            self,
            CheckpointCompletedEvent(
                location=result,
                provider=provider_name,
                branch=branch_snapshot,
                parent_id=parent_id_snapshot,
                checkpoint_id=self._provider.extract_id(result),
                duration_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )

    def checkpoint(self, location: str) -> str:
        """Write a checkpoint.

        Args:
            location: Storage destination. For JsonProvider this is a directory
                path; for SqliteProvider it is a database file path.

        Returns:
            A location identifier for the saved checkpoint.
        """
        # Under the same lock as automatic checkpoints, so a manual write
        # never reads the parent id another write is about to replace.
        with self._write_lock:
            provider_name, parent_id_snapshot, branch_snapshot, start = (
                self._begin_checkpoint(location)
            )
            try:
                _prepare_entities(self.root)
                result = self._provider.checkpoint(
                    self.model_dump_json(),
                    location,
                    parent_id=parent_id_snapshot,
                    branch=branch_snapshot,
                )
                self._chain_lineage(self._provider, result)
            except Exception as exc:
                self._emit_checkpoint_failed(
                    location, provider_name, branch_snapshot, parent_id_snapshot, exc
                )
                raise

            self._emit_checkpoint_completed(
                result, provider_name, branch_snapshot, parent_id_snapshot, start
            )
            return result

    async def acheckpoint(self, location: str) -> str:
        """Async version of :meth:`checkpoint`.

        The write runs synchronously under the run's write lock, as automatic
        checkpoints do. Awaiting while holding it would let an automatic
        checkpoint on the same event loop thread re-enter the lock and fork
        the lineage.

        Args:
            location: Storage destination. For JsonProvider this is a directory
                path; for SqliteProvider it is a database file path.

        Returns:
            A location identifier for the saved checkpoint.
        """
        return self.checkpoint(location)

    def fork(self, branch: str | None = None) -> None:
        """Create a new execution branch and write an initial checkpoint.

        If this state was restored from a checkpoint, an initial checkpoint
        is written on the new branch so the fork point is recorded.

        Args:
            branch: Branch label. Auto-generated from the current checkpoint
                ID if not provided. Always unique — safe to call multiple
                times without collisions.
        """
        if branch:
            new_branch = branch
        elif self._checkpoint_id:
            new_branch = f"fork/{self._checkpoint_id}_{uuid.uuid4().hex[:6]}"
        else:
            new_branch = f"fork/{uuid.uuid4().hex[:8]}"

        parent_branch: str | None = self._branch
        parent_checkpoint_id: str | None = self._checkpoint_id

        crewai_event_bus.emit(
            self,
            CheckpointForkStartedEvent(
                branch=new_branch,
                parent_branch=parent_branch,
                parent_checkpoint_id=parent_checkpoint_id,
            ),
        )
        with self._write_lock:
            self._branch = new_branch
        crewai_event_bus.emit(
            self,
            CheckpointForkCompletedEvent(
                branch=new_branch,
                parent_branch=parent_branch,
                parent_checkpoint_id=parent_checkpoint_id,
            ),
        )

    @classmethod
    def from_checkpoint(cls, config: CheckpointConfig, **kwargs: Any) -> RuntimeState:
        """Restore a RuntimeState from a checkpoint.

        Args:
            config: Checkpoint configuration with ``restore_from`` set.
            **kwargs: Passed to ``model_validate_json``.

        Returns:
            A restored RuntimeState.
        """
        if config.restore_from is None:
            raise ValueError("CheckpointConfig.restore_from must be set")
        location = str(config.restore_from)

        crewai_event_bus.emit(config, CheckpointRestoreStartedEvent(location=location))
        start: float = time.perf_counter()
        provider_name: str | None = None
        try:
            provider = _restore_provider(config, location)
            provider_name = type(provider).__name__
            raw = provider.from_checkpoint(location)
            state = _load_state(cls, raw, provider, location, kwargs)
            state._provider = provider
            checkpoint_id = provider.extract_id(location)
            state._checkpoint_id = checkpoint_id
            state._parent_id = checkpoint_id
        except Exception as exc:
            crewai_event_bus.emit(
                config,
                CheckpointRestoreFailedEvent(
                    location=location,
                    provider=provider_name,
                    error=str(exc),
                ),
            )
            raise

        crewai_event_bus.emit(
            config,
            CheckpointRestoreCompletedEvent(
                location=location,
                provider=provider_name,
                checkpoint_id=checkpoint_id,
                branch=state._branch,
                parent_id=state._parent_id,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )
        return state

    @classmethod
    async def afrom_checkpoint(
        cls, config: CheckpointConfig, **kwargs: Any
    ) -> RuntimeState:
        """Async version of :meth:`from_checkpoint`.

        Args:
            config: Checkpoint configuration with ``restore_from`` set.
            **kwargs: Passed to ``model_validate_json``.

        Returns:
            A restored RuntimeState.
        """
        if config.restore_from is None:
            raise ValueError("CheckpointConfig.restore_from must be set")
        location = str(config.restore_from)

        crewai_event_bus.emit(config, CheckpointRestoreStartedEvent(location=location))
        start: float = time.perf_counter()
        provider_name: str | None = None
        try:
            provider = _restore_provider(config, location)
            provider_name = type(provider).__name__
            raw = await provider.afrom_checkpoint(location)
            state = _load_state(cls, raw, provider, location, kwargs)
            state._provider = provider
            checkpoint_id = provider.extract_id(location)
            state._checkpoint_id = checkpoint_id
            state._parent_id = checkpoint_id
        except Exception as exc:
            crewai_event_bus.emit(
                config,
                CheckpointRestoreFailedEvent(
                    location=location,
                    provider=provider_name,
                    error=str(exc),
                ),
            )
            raise

        crewai_event_bus.emit(
            config,
            CheckpointRestoreCompletedEvent(
                location=location,
                provider=provider_name,
                checkpoint_id=checkpoint_id,
                branch=state._branch,
                parent_id=state._parent_id,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            ),
        )
        return state


def _load_state(
    cls: type[RuntimeState],
    raw: str,
    provider: BaseProvider,
    location: str,
    kwargs: dict[str, Any],
) -> RuntimeState:
    """Validate a checkpoint and point its checkpoint configs at its storage.

    A checkpoint file is data the caller may not have written, so the
    configs in it don't choose where the resumed run writes: that would let
    the file send later snapshots, which hold the live run, anywhere, and
    prune files there. Each one keeps its other settings but writes with the
    provider that read the checkpoint, next to it.

    Args:
        cls: The state class to validate into.
        raw: The serialized checkpoint.
        provider: The provider that read *raw*.
        location: Where *raw* was read from.
        kwargs: Passed to ``model_validate_json``.

    Returns:
        The validated state.
    """
    restored: list[CheckpointConfig] = []
    context = {
        **(kwargs.pop("context", None) or {}),
        RESTORED_CONFIGS_CONTEXT_KEY: restored,
    }
    state = cls.model_validate_json(raw, context=context, **kwargs)
    storage = _checkpoint_storage(provider, location, state._branch)
    if storage is not None:
        for config in restored:
            config.location, config.provider = storage
    return state


def _checkpoint_storage(
    provider: BaseProvider, location: str, branch: str
) -> tuple[str, JsonProvider | SqliteProvider] | None:
    """Return the storage holding the checkpoint at *location*.

    Args:
        provider: The provider that read the checkpoint.
        location: The checkpoint's location, as passed to ``restore_from``.
        branch: The branch the checkpoint was written on.

    Returns:
        The location and provider to keep writing with: the SQLite database,
        or the directory a JSON checkpoint's branch folder sits in (its own
        folder if it is not in one). None for other providers.
    """
    if isinstance(provider, SqliteProvider):
        return location.rsplit("#", 1)[0], provider
    if not isinstance(provider, JsonProvider):
        return None
    directory = Path(location).parent
    branch_parts = Path(branch).parts
    if branch_parts and directory.parts[-len(branch_parts) :] == branch_parts:
        directory = directory.parents[len(branch_parts) - 1]
    return str(directory), provider


def _restore_provider(config: CheckpointConfig, location: str) -> BaseProvider:
    """Pick the provider that reads *location*.

    A provider set explicitly on *config* wins, so backends other than the
    filesystem (a key-value store, for example) can restore. Otherwise the
    provider is detected from the file.

    Args:
        config: The restore configuration.
        location: The checkpoint location being restored.

    Returns:
        The provider to read the checkpoint with.
    """
    from crewai.state.provider.utils import detect_provider

    if "provider" in config.model_fields_set:
        return config.provider
    return detect_provider(location)


def load_checkpoint_isolated(config: CheckpointConfig) -> RuntimeState:
    """Read a checkpoint without touching the caller's runtime state.

    Rebuilding the checkpoint's entities emits events (a Flow emits
    ``flow_created``). Running the load in a copied context, with no runtime
    state and replay mode on, keeps those entities out of the caller's
    ``RuntimeState`` and stops them from writing checkpoints of their own.

    Args:
        config: Checkpoint configuration with ``restore_from`` set.

    Returns:
        The restored RuntimeState.
    """

    def _load() -> RuntimeState:
        crewai_event_bus.reset_runtime_state()
        _replaying.set(True)
        return RuntimeState.from_checkpoint(config, context={"from_checkpoint": True})

    return contextvars.copy_context().run(_load)


def _prepare_entities(root: list[Entity]) -> None:
    """Capture execution context and sync checkpoint fields on each entity.

    Args:
        root: List of entities to prepare for serialization.
    """
    for entity in root:
        entity.execution_context = capture_execution_context()
        _sync_checkpoint_fields(entity)
