"""Backwards-compatible re-export surface for the Flow framework.

The implementation now lives in three modules, split by concern:

- ``crewai.flow.dsl`` -- authoring decorators (``@start`` / ``@listen`` /
  ``@router``, ``or_`` / ``and_``) and Python Flow class projection
- ``crewai.flow.flow_definition`` -- the serializable Flow Definition contract
- ``crewai.flow.runtime`` -- the Flow execution engine and state
- ``crewai.flow.conversational_mixin`` -- conversational
  runtime extension composed onto the public ``Flow`` class

Prefer importing from those modules in new code; this module preserves the
historical ``crewai.flow.flow`` import path.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel

from crewai.flow.conversational_mixin import _ConversationalMixin
from crewai.flow.dsl import and_, listen, or_, router, start
from crewai.flow.flow_context import current_flow_kickoff

# Never exported here before, but the AGENTS.md scaffolded by crewai
# 1.10.0-1.15.28 taught `from crewai.flow.flow import persist`.
from crewai.flow.persistence import persist
from crewai.flow.runtime import (
    _INITIAL_STATE_CLASS_MARKER,
    Flow as RuntimeFlow,
    FlowMeta,
    FlowState,
)
from crewai.state.checkpoint_config import CheckpointConfig
from crewai.types.streaming import AsyncStreamSession


if TYPE_CHECKING:
    from crewai_files import FileInput


T = TypeVar("T", bound=dict[str, Any] | BaseModel)

_kickoff_guard_lock = threading.Lock()


class FlowAlreadyRunningError(RuntimeError):
    """Raised when a kickoff overlaps a run already in progress on one Flow instance.

    A Flow instance keeps the active run's state, method outputs and pending
    events on the instance, so two overlapping kickoffs on the same instance
    would share them and one run could return the other run's output or None.
    Wait for the running kickoff to finish, or create a separate Flow instance
    for each concurrent run.
    """


class Flow(_ConversationalMixin, RuntimeFlow[T]):
    """Public Flow class with conversational extension behavior."""

    async def kickoff_async(
        self,
        inputs: dict[str, Any] | None = None,
        input_files: dict[str, FileInput] | None = None,
        from_checkpoint: CheckpointConfig | None = None,
        restore_from_state_id: str | None = None,
    ) -> Any | AsyncStreamSession[Any]:
        """Start the flow execution asynchronously, one run per instance at a time.

        A Flow instance keeps its state, method outputs and pending events on
        the instance, so it runs one kickoff at a time. Calling ``kickoff_async``
        (or ``kickoff``/``akickoff``, which go through it) on an instance whose
        previous kickoff is still running raises ``FlowAlreadyRunningError``
        rather than letting the runs overwrite each other's outputs. A kickoff
        started from inside a running method of the same instance (a nested,
        reentrant kickoff) is still allowed. For concurrent runs, create one
        Flow instance per run.

        Args:
            inputs: Optional dictionary containing input values and/or a state ID for restoration.
            input_files: Optional dict of named file inputs for the flow.
            from_checkpoint: Optional checkpoint config.
            restore_from_state_id: Optional UUID of a previously-persisted flow
                whose latest snapshot should hydrate this run's state.

        Returns:
            The final output from the flow.

        Raises:
            FlowAlreadyRunningError: If another kickoff of this instance is
                still in progress in a different task or thread.
        """
        reentrant = current_flow_kickoff.get() is self
        owns_slot = False
        if not reentrant:
            with _kickoff_guard_lock:
                if getattr(self, "_kickoff_in_progress", False):
                    raise FlowAlreadyRunningError(
                        f"Flow '{self.name or type(self).__name__}' is already running: "
                        "wait for the running kickoff to finish, or create a new "
                        "Flow instance for each concurrent run."
                    )
                self._kickoff_in_progress = True
                owns_slot = True
        token = current_flow_kickoff.set(self)
        try:
            return await super().kickoff_async(
                inputs=inputs,
                input_files=input_files,
                from_checkpoint=from_checkpoint,
                restore_from_state_id=restore_from_state_id,
            )
        finally:
            current_flow_kickoff.reset(token)
            if owns_slot:
                self._kickoff_in_progress = False


__all__ = [
    "_INITIAL_STATE_CLASS_MARKER",
    "Flow",
    "FlowAlreadyRunningError",
    "FlowMeta",
    "FlowState",
    "and_",
    "listen",
    "or_",
    "persist",
    "router",
    "start",
]
