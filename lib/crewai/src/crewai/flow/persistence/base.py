"""Base class for flow state persistence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING, Any

from crewai_core.constants import DEFAULT_HISTORY_LIMIT
from pydantic import BaseModel, ConfigDict, Field


if TYPE_CHECKING:
    from crewai.flow.async_feedback.types import PendingFeedbackContext


_persistence_registry: dict[str, type[FlowPersistence]] = {}


class FlowStateHistoryRecord(BaseModel):
    """Metadata for one persisted state snapshot of a flow.

    Attributes:
        id: Stable ID of the snapshot within the backend; increases with each
            save. This is not the flow's ``state.id`` and cannot be passed to
            ``kickoff(restore_from_state_id=...)``.
        method_name: Name of the flow method that produced the snapshot.
        timestamp: When the snapshot was saved.
    """

    model_config = ConfigDict(frozen=True)

    id: int
    method_name: str
    timestamp: datetime


class FlowPersistence(BaseModel, ABC):
    """Abstract base class for flow state persistence.

    This class defines the interface that all persistence implementations must follow.
    It supports both structured (Pydantic BaseModel) and unstructured (dict) states.

    For async human feedback support, implementations can optionally override:
    - save_pending_feedback(): Saves state with pending feedback context
    - load_pending_feedback(): Loads state and pending feedback context
    - clear_pending_feedback(): Clears pending feedback after resume

    Backends that retain every saved snapshot can optionally override
    list_state_history() to expose paginated snapshot metadata.
    """

    persistence_type: str = Field(default="base")

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "__abstractmethods__", set()):
            _persistence_registry[cls.__name__] = cls

    @abstractmethod
    def init_db(self) -> None:
        """Initialize the persistence backend.

        This method should handle any necessary setup, such as:
        - Creating tables
        - Establishing connections
        - Setting up indexes
        """

    @abstractmethod
    def save_state(
        self, flow_uuid: str, method_name: str, state_data: dict[str, Any] | BaseModel
    ) -> None:
        """Persist the flow state after method completion.

        Args:
            flow_uuid: Unique identifier for the flow instance
            method_name: Name of the method that just completed
            state_data: Current state data (either dict or Pydantic model)
        """

    @abstractmethod
    def load_state(self, flow_uuid: str) -> dict[str, Any] | None:
        """Load the most recent state for a given flow UUID.

        Args:
            flow_uuid: Unique identifier for the flow instance

        Returns:
            The most recent state as a dictionary, or None if no state exists
        """

    def list_state_history(
        self,
        flow_uuid: str,
        *,
        limit: int = DEFAULT_HISTORY_LIMIT,
        offset: int = 0,
    ) -> list[FlowStateHistoryRecord]:
        """List metadata for persisted state snapshots of a flow.

        Optional override for backends that retain snapshot history. The
        default raises ``NotImplementedError``.

        Args:
            flow_uuid: Unique identifier for the flow instance
            limit: Maximum number of records to return (1 to ``MAX_HISTORY_LIMIT``)
            offset: Number of records to skip

        Returns:
            Records ordered oldest first.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support listing state history"
        )

    def save_pending_feedback(
        self,
        flow_uuid: str,
        context: PendingFeedbackContext,
        state_data: dict[str, Any] | BaseModel,
    ) -> None:
        """Save state with a pending feedback marker.

        This method is called when a flow is paused waiting for async human
        feedback. The default implementation just saves the state without
        the pending feedback context. Override to store the context.

        Args:
            flow_uuid: Unique identifier for the flow instance
            context: The pending feedback context with all resume information
            state_data: Current state data
        """
        # Default: just save the state without pending context
        self.save_state(flow_uuid, context.method_name, state_data)

    def load_pending_feedback(
        self,
        flow_uuid: str,
    ) -> tuple[dict[str, Any], PendingFeedbackContext] | None:
        """Load state and pending feedback context.

        This method is called when resuming a paused flow. Override to
        load both the state and the pending feedback context.

        Args:
            flow_uuid: Unique identifier for the flow instance

        Returns:
            Tuple of (state_data, pending_context) if pending feedback exists,
            None otherwise.
        """
        return None

    def clear_pending_feedback(self, flow_uuid: str) -> None:
        """Clear the pending feedback marker after successful resume.

        This is called after feedback is received and the flow resumes.
        Optional override to remove the pending feedback marker.

        Args:
            flow_uuid: Unique identifier for the flow instance
        """

    def claim_pending_feedback(
        self,
        flow_uuid: str,
        expected_requested_at: datetime | None = None,
    ) -> bool:
        """Atomically claim pending feedback for one resume request.

        Override in backends that store pending feedback so two requests that
        loaded the same paused flow cannot both run its listeners. The default
        allows resuming for backends without pending feedback storage.

        Args:
            flow_uuid: Unique identifier for the flow instance
            expected_requested_at: Request timestamp the caller loaded. A
                backend should reject the claim if the stored request differs.

        Returns:
            True if the caller may resume the flow, False if another request
            already claimed it or the stored request no longer matches.
        """
        return True

    def release_pending_feedback(self, flow_uuid: str) -> None:
        """Release a pending feedback claim after a failed resume attempt.

        The pending feedback itself is kept so a later request can retry.

        Args:
            flow_uuid: Unique identifier for the flow instance
        """
