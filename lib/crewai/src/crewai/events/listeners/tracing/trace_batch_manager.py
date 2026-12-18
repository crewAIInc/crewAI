from dataclasses import dataclass, field
from datetime import datetime, timezone
from logging import getLogger
from threading import Condition, Lock
import time
from typing import Any
import uuid

from crewai_core.plus_api import (
    TraceBatchInitPayload,
    TraceBatchMetadata,
    TraceEventsPayload,
    TraceExecutionContext,
    TraceExecutionMetadata,
    TraceFinalizePayload,
)
from crewai_core.project import get_project_id
from crewai_core.settings import Settings
from rich.console import Console
from rich.panel import Panel

from crewai.auth.token import AuthError, get_auth_token
from crewai.constants import DEFAULT_CREWAI_ENTERPRISE_URL
from crewai.events.listeners.tracing.types import TraceEvent
from crewai.events.listeners.tracing.utils import (
    get_user_id,
    is_tracing_enabled_in_context,
    is_tui_mode,
    should_auto_collect_first_time_traces,
)
from crewai.plus_api import PlusAPI
from crewai.telemetry.telemetry import Telemetry
from crewai.version import get_crewai_version


logger = getLogger(__name__)


@dataclass
class TraceBatch:
    """Batch of events to send to backend"""

    version: str = field(default_factory=get_crewai_version)
    batch_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_context: dict[str, str] = field(default_factory=dict)
    execution_metadata: dict[str, Any] = field(default_factory=dict)
    events: list[TraceEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "batch_id": self.batch_id,
            "user_context": self.user_context,
            "execution_metadata": self.execution_metadata,
            "events": [event.to_dict() for event in self.events],
        }


class TraceBatchManager:
    """Single responsibility: Manage batches and event buffering"""

    def __init__(self) -> None:
        self._init_lock = Lock()
        self._batch_ready_cv = Condition(self._init_lock)
        self._pending_events_lock = Lock()
        self._pending_events_cv = Condition(self._pending_events_lock)
        self._pending_events_count = 0
        self._finalize_lock = Lock()

        self.is_current_batch_ephemeral = False
        self.trace_batch_id: str | None = None
        self.current_batch: TraceBatch | None = None
        self.event_buffer: list[TraceEvent] = []
        self.execution_start_times: dict[str, datetime] = {}
        self.batch_owner_type: str | None = None
        self.batch_owner_id: str | None = None
        self.defer_session_finalization: bool = False
        self._batch_finalized: bool = False
        self.backend_initialized: bool = False
        self.trace_url: str | None = None
        self.ephemeral_trace_url: str | None = None
        self._telemetry: Telemetry = Telemetry()
        try:
            # Built while `import crewai` runs, so it must not send the saved
            # refresh token anywhere; a kickoff renews the login when it traces.
            self.plus_api = PlusAPI(
                api_key=get_auth_token(refresh=False),
            )
        except AuthError:
            self.plus_api = PlusAPI()
        self.ephemeral_trace_url = None

    def initialize_batch(
        self,
        user_context: dict[str, str],
        execution_metadata: dict[str, Any],
        use_ephemeral: bool = False,
    ) -> TraceBatch:
        """Initialize a new trace batch (thread-safe)"""
        with self._batch_ready_cv:
            if self.current_batch is not None:
                # Lazy init (e.g. DefaultEnvEvent) may have created the batch without
                # execution_type; merge metadata from a later flow/crew initializer.
                self.current_batch.execution_metadata.update(execution_metadata)
                logger.debug(
                    "Batch already initialized, merged execution metadata and skipped duplicate initialization"
                )
                return self.current_batch

            self.current_batch = TraceBatch(
                user_context=user_context, execution_metadata=execution_metadata
            )
            self.is_current_batch_ephemeral = use_ephemeral
            self._batch_finalized = False

            self.record_start_time("execution")

            if should_auto_collect_first_time_traces() or (
                is_tui_mode() and not is_tracing_enabled_in_context()
            ):
                self.trace_batch_id = self.current_batch.batch_id
            else:
                self._initialize_backend_batch(
                    user_context, execution_metadata, use_ephemeral
                )
                self.backend_initialized = self.trace_batch_id is not None

            self._batch_ready_cv.notify_all()
            return self.current_batch

    def _initialize_backend_batch(
        self,
        user_context: dict[str, str],
        execution_metadata: dict[str, Any],
        use_ephemeral: bool = False,
        skip_context_check: bool = False,
    ) -> None:
        """Send batch initialization to backend"""

        if not skip_context_check and not is_tracing_enabled_in_context():
            return None

        if not self.plus_api or not self.current_batch:
            return None

        try:
            execution_context: TraceExecutionContext = {
                "crew_fingerprint": execution_metadata.get("crew_fingerprint"),
                "crew_name": execution_metadata.get("crew_name", None),
                "flow_name": execution_metadata.get("flow_name", None),
                "crewai_version": self.current_batch.version,
                "privacy_level": user_context.get("privacy_level", "standard"),
                # Read-only: never mints an id. Sent on both the ephemeral and
                # authenticated paths, so a project's traces stay attributable
                # to it before and after the user creates an account.
                "project_id": get_project_id(),
            }
            execution_metadata_payload: TraceExecutionMetadata = {
                "expected_duration_estimate": execution_metadata.get(
                    "expected_duration_estimate", 300
                ),
                "agent_count": execution_metadata.get("agent_count", 0),
                "task_count": execution_metadata.get("task_count", 0),
                "flow_method_count": execution_metadata.get("flow_method_count", 0),
                "execution_started_at": datetime.now(timezone.utc).isoformat(),
            }
            payload: TraceBatchInitPayload = {
                "trace_id": self.current_batch.batch_id,
                "execution_type": execution_metadata.get("execution_type", "crew"),
                "execution_context": execution_context,
                "execution_metadata": execution_metadata_payload,
            }
            if use_ephemeral:
                payload["ephemeral_trace_id"] = self.current_batch.batch_id
                payload["user_identifier"] = get_user_id()

            max_retries = 1
            response = None

            try:
                for attempt in range(max_retries + 1):
                    response = (
                        self.plus_api.initialize_ephemeral_trace_batch(payload)
                        if use_ephemeral
                        else self.plus_api.initialize_trace_batch(payload)
                    )
                    if response is not None and response.status_code < 500:
                        break
                    if attempt < max_retries:
                        logger.debug(
                            f"Trace batch init attempt {attempt + 1} failed "
                            f"(status={response.status_code if response else 'None'}), retrying..."
                        )
                        time.sleep(0.2)
            except Exception as e:
                logger.warning(
                    f"Error initializing trace batch: {e}. Continuing without tracing."
                )
                self.trace_batch_id = None
                return None

            if response is None:
                logger.warning(
                    "Trace batch initialization failed gracefully. Continuing without tracing."
                )
                self.trace_batch_id = None
                return None

            # Fall back to ephemeral on auth failure (expired/revoked token)
            if response.status_code in [401, 403] and not use_ephemeral:
                logger.warning(
                    "Auth rejected by server, falling back to ephemeral tracing."
                )
                self.is_current_batch_ephemeral = True
                return self._initialize_backend_batch(
                    user_context,
                    execution_metadata,
                    use_ephemeral=True,
                    skip_context_check=skip_context_check,
                )

            if response.status_code in [201, 200]:
                self.is_current_batch_ephemeral = use_ephemeral
                response_data = response.json()
                self.trace_batch_id = (
                    response_data["trace_id"]
                    if not use_ephemeral
                    else response_data["ephemeral_trace_id"]
                )
            else:
                logger.warning(
                    f"Trace batch initialization returned status {response.status_code}. Continuing without tracing."
                )
                self.trace_batch_id = None

        except Exception as e:
            logger.warning(
                f"Error initializing trace batch: {e}. Continuing without tracing."
            )
            self.trace_batch_id = None

    def _mark_batch_as_failed(self, trace_batch_id: str, error_message: str) -> None:
        """Mark a trace batch as failed, routing to the correct endpoint."""
        if self.is_current_batch_ephemeral:
            self.plus_api.mark_ephemeral_trace_batch_as_failed(
                trace_batch_id, error_message
            )
        else:
            self.plus_api.mark_trace_batch_as_failed(trace_batch_id, error_message)

    def begin_event_processing(self) -> None:
        """Mark that an event handler started processing (for synchronization)."""
        with self._pending_events_lock:
            self._pending_events_count += 1

    def end_event_processing(self) -> None:
        """Mark that an event handler finished processing (for synchronization)."""
        with self._pending_events_cv:
            self._pending_events_count -= 1
            if self._pending_events_count == 0:
                self._pending_events_cv.notify_all()

    def wait_for_pending_events(self, timeout: float = 2.0) -> bool:
        """Wait for all pending event handlers to finish processing

        Args:
            timeout: Maximum time to wait in seconds (default: 2.0)

        Returns:
            True if all handlers completed, False if timeout occurred
        """
        with self._pending_events_cv:
            if self._pending_events_count > 0:
                logger.debug(
                    f"Waiting for {self._pending_events_count} pending event handlers..."
                )
                self._pending_events_cv.wait(timeout)
                if self._pending_events_count > 0:
                    logger.error(
                        f"Timeout waiting for event handlers. {self._pending_events_count} still pending. Events may be incomplete!"
                    )
                    return False
        return True

    def add_event(self, trace_event: TraceEvent) -> None:
        """Add event to buffer"""
        self.event_buffer.append(trace_event)

    def _send_events_to_backend(self) -> int:
        """Send buffered events to backend with graceful failure handling"""
        if not self.plus_api or not self.trace_batch_id or not self.event_buffer:
            return 500
        try:
            batch_metadata: TraceBatchMetadata = {
                "events_count": len(self.event_buffer),
                "batch_sequence": 1,
                "is_final_batch": False,
            }
            payload: TraceEventsPayload = {
                "events": [event.to_dict() for event in self.event_buffer],
                "batch_metadata": batch_metadata,
            }

            response = (
                self.plus_api.send_ephemeral_trace_events(self.trace_batch_id, payload)
                if self.is_current_batch_ephemeral
                else self.plus_api.send_trace_events(self.trace_batch_id, payload)
            )

            if response is None:
                logger.warning("Failed to send trace events. Events will be lost.")
                return 500

            if response.status_code in [200, 201]:
                self.event_buffer.clear()
                return 200

            logger.error(
                f"Failed to send events: {response.status_code}. Response: {response.text}. Events will be lost."
            )
            return 500

        except Exception as e:
            logger.warning(
                f"Error sending events to backend: {e}. Events will be lost."
            )
            return 500

    def finalize_batch(self) -> TraceBatch | None:
        """Finalize batch and return it for sending"""

        if self._batch_finalized:
            return None

        if not self.current_batch or not is_tracing_enabled_in_context():
            return None

        all_handlers_completed = self.wait_for_pending_events()

        if not all_handlers_completed and self.trace_batch_id:
            logger.error(
                "Event handler timeout - marking batch as failed due to incomplete events"
            )
            self._mark_batch_as_failed(
                self.trace_batch_id,
                "Timeout waiting for event handlers - events incomplete",
            )
            return None

        sorted_events = sorted(
            self.event_buffer,
            key=lambda e: (
                e.emission_sequence
                if e.emission_sequence is not None
                else float("inf"),
                e.timestamp if hasattr(e, "timestamp") and e.timestamp else "",
            ),
        )

        self.current_batch.events = sorted_events
        events_sent_count = len(sorted_events)
        if sorted_events:
            self.event_buffer = sorted_events
            events_sent_to_backend_status = self._send_events_to_backend()
            if events_sent_to_backend_status == 500 and self.trace_batch_id:
                self._mark_batch_as_failed(
                    self.trace_batch_id, "Error sending events to backend"
                )
                return None
        if not self._finalize_backend_batch(events_sent_count):
            return None

        finalized_batch = self.current_batch

        self.batch_owner_type = None
        self.batch_owner_id = None

        self.current_batch = None
        self.event_buffer.clear()
        self.trace_batch_id = None
        self.is_current_batch_ephemeral = False
        self._batch_finalized = True

        self._cleanup_batch_data()

        return finalized_batch

    def _finalize_backend_batch(self, events_count: int = 0) -> bool:
        """Send batch finalization to backend

        Args:
            events_count: Number of events that were successfully sent
        """
        with self._finalize_lock:
            batch_id = self.trace_batch_id
            is_ephemeral = self.is_current_batch_ephemeral
            if self._batch_finalized or not self.plus_api or not batch_id:
                return True

            try:
                payload: TraceFinalizePayload = {
                    "status": "completed",
                    "duration_ms": self.calculate_duration("execution"),
                    "final_event_count": events_count,
                }

                response = (
                    self.plus_api.finalize_ephemeral_trace_batch(batch_id, payload)
                    if is_ephemeral
                    else self.plus_api.finalize_trace_batch(batch_id, payload)
                )

                if response.status_code == 200:
                    self._batch_finalized = True
                    # Emitted on finalize, not init: a batch that initializes but
                    # fails to send never lands in AMP. Records only that a batch
                    # arrived, never its contents.
                    self._telemetry.feature_usage_span(
                        "tracing:ephemeral_sent"
                        if is_ephemeral
                        else "tracing:authenticated_sent"
                    )
                    access_code = response.json().get("access_code", None)
                    console = Console()
                    settings = Settings()
                    base_url = (
                        settings.enterprise_base_url or DEFAULT_CREWAI_ENTERPRISE_URL
                    )
                    return_link = (
                        f"{base_url}/crewai_plus/trace_batches/{batch_id}"
                        if not is_ephemeral and access_code is None
                        else f"{base_url}/crewai_plus/ephemeral_trace_batches/{batch_id}?access_code={access_code}"
                    )

                    self.trace_url = return_link
                    if is_ephemeral:
                        self.ephemeral_trace_url = return_link

                    message_parts = [
                        f"✅ Trace batch finalized with session ID: {batch_id}",
                        "",
                        f"🔗 View here: {return_link}",
                    ]

                    if access_code:
                        message_parts.append(f"🔑 Access Code: {access_code}")

                    panel = Panel(
                        "\n".join(message_parts),
                        title="Trace Batch Finalization",
                        border_style="green",
                    )
                    if (
                        not should_auto_collect_first_time_traces()
                        and not is_tui_mode()
                    ):
                        try:
                            console.print(panel)
                        except UnicodeEncodeError:
                            # stdout cannot encode the panel (e.g. a cp1252
                            # pipe on Windows). The batch is already
                            # finalized, so log a plain line instead of
                            # reporting the batch as failed.
                            logger.info(
                                "Trace batch %s finalized. View here: %s",
                                batch_id,
                                return_link,
                            )
                    return True

                logger.error(
                    f"❌ Failed to finalize trace batch: {response.status_code} - {response.text}"
                )
                self._mark_batch_as_failed(batch_id, response.text)
                return False

            except Exception as e:
                logger.error(f"❌ Error finalizing trace batch: {e}")
                try:
                    self._mark_batch_as_failed(batch_id, str(e))
                except Exception:
                    logger.debug(
                        "Could not mark trace batch as failed (network unavailable)"
                    )
                return False

    def _cleanup_batch_data(self) -> None:
        """Clean up batch data after successful finalization to free memory"""
        try:
            if hasattr(self, "event_buffer") and self.event_buffer:
                self.event_buffer.clear()

            if hasattr(self, "current_batch") and self.current_batch:
                if hasattr(self.current_batch, "events") and self.current_batch.events:
                    self.current_batch.events.clear()
                self.current_batch = None

            if hasattr(self, "batch_sequence"):
                self.batch_sequence = 0

        except Exception as e:
            logger.error(f"Warning: Error during cleanup: {e}")

    def has_events(self) -> bool:
        """Check if there are events in the buffer"""
        return len(self.event_buffer) > 0

    def get_event_count(self) -> int:
        """Get number of events in buffer"""
        return len(self.event_buffer)

    def is_batch_initialized(self) -> bool:
        """Check if batch is initialized"""
        return self.current_batch is not None

    def wait_for_batch_initialization(self, timeout: float = 2.0) -> bool:
        """Wait for batch to be initialized.

        Args:
            timeout: Maximum time to wait in seconds (default: 2.0)

        Returns:
            True if batch was initialized, False if timeout occurred
        """
        with self._batch_ready_cv:
            if self.current_batch is not None:
                return True
            return self._batch_ready_cv.wait_for(
                lambda: self.current_batch is not None, timeout=timeout
            )

    def record_start_time(self, key: str) -> None:
        """Record start time for duration calculation"""
        self.execution_start_times[key] = datetime.now(timezone.utc)

    def calculate_duration(self, key: str) -> int:
        """Calculate duration in milliseconds from recorded start time"""
        start_time = self.execution_start_times.get(key)
        if start_time:
            duration_ms = int(
                (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
            )
            del self.execution_start_times[key]
            return duration_ms
        return 0

    def get_trace_id(self) -> str | None:
        """Get current trace ID"""
        if self.current_batch:
            return self.current_batch.user_context.get("trace_id")
        return None
