"""Tests for async human feedback functionality.

This module tests the async/non-blocking human feedback flow, including:
- PendingFeedbackContext creation and serialization
- HumanFeedbackPending exception handling
- HumanFeedbackProvider protocol
- ConsoleProvider
- Flow.from_pending() and Flow.resume()
- SQLite persistence with pending feedback
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import sqlite3
import tempfile
import threading
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from crewai.flow import Flow, HumanFeedbackResult, start, listen, human_feedback
from crewai.flow.async_feedback import (
    ConsoleProvider,
    HumanFeedbackPending,
    HumanFeedbackProvider,
    PendingFeedbackContext,
)
from crewai.flow.human_feedback import HumanFeedbackCollapseError
from crewai.flow.persistence import FlowPersistence, SQLiteFlowPersistence, persist


# PendingFeedbackContext Tests


class TestPendingFeedbackContext:
    """Tests for PendingFeedbackContext dataclass."""

    def test_create_basic_context(self) -> None:
        """Test creating a basic pending feedback context."""
        context = PendingFeedbackContext(
            flow_id="test-flow-123",
            flow_class="myapp.flows.ReviewFlow",
            method_name="review_content",
            method_output="Content to review",
            message="Please review this content:",
        )

        assert context.flow_id == "test-flow-123"
        assert context.flow_class == "myapp.flows.ReviewFlow"
        assert context.method_name == "review_content"
        assert context.method_output == "Content to review"
        assert context.message == "Please review this content:"
        assert context.emit is None
        assert context.default_outcome is None
        assert context.metadata == {}
        assert isinstance(context.requested_at, datetime)

    def test_create_context_with_emit(self) -> None:
        """Test creating context with routing outcomes."""
        context = PendingFeedbackContext(
            flow_id="test-flow-456",
            flow_class="myapp.flows.ApprovalFlow",
            method_name="submit_for_approval",
            method_output={"document": "content"},
            message="Approve or reject:",
            emit=["approved", "rejected", "needs_revision"],
            default_outcome="needs_revision",
            llm="gpt-4o-mini",
        )

        assert context.emit == ["approved", "rejected", "needs_revision"]
        assert context.default_outcome == "needs_revision"
        assert context.llm == "gpt-4o-mini"

    def test_to_dict_serialization(self) -> None:
        """Test serializing context to dictionary."""
        context = PendingFeedbackContext(
            flow_id="test-flow-789",
            flow_class="myapp.flows.TestFlow",
            method_name="test_method",
            method_output={"key": "value"},
            message="Test message",
            emit=["yes", "no"],
            metadata={"channel": "#reviews"},
        )

        result = context.to_dict()

        assert result["flow_id"] == "test-flow-789"
        assert result["flow_class"] == "myapp.flows.TestFlow"
        assert result["method_name"] == "test_method"
        assert result["method_output"] == {"key": "value"}
        assert result["message"] == "Test message"
        assert result["emit"] == ["yes", "no"]
        assert result["metadata"] == {"channel": "#reviews"}
        assert "requested_at" in result

    def test_from_dict_deserialization(self) -> None:
        """Test deserializing context from dictionary."""
        data = {
            "flow_id": "test-flow-abc",
            "flow_class": "myapp.flows.TestFlow",
            "method_name": "my_method",
            "method_output": "output value",
            "message": "Feedback message",
            "emit": ["option_a", "option_b"],
            "default_outcome": "option_a",
            "metadata": {"user_id": "123"},
            "llm": "gpt-4o-mini",
            "requested_at": "2024-01-15T10:30:00",
        }

        context = PendingFeedbackContext.from_dict(data)

        assert context.flow_id == "test-flow-abc"
        assert context.flow_class == "myapp.flows.TestFlow"
        assert context.method_name == "my_method"
        assert context.emit == ["option_a", "option_b"]
        assert context.default_outcome == "option_a"
        assert context.llm == "gpt-4o-mini"

    def test_roundtrip_serialization(self) -> None:
        """Test that to_dict/from_dict roundtrips correctly."""
        original = PendingFeedbackContext(
            flow_id="roundtrip-test",
            flow_class="test.TestFlow",
            method_name="test",
            method_output={"nested": {"data": [1, 2, 3]}},
            message="Test",
            emit=["a", "b"],
            metadata={"key": "value"},
        )

        serialized = original.to_dict()
        restored = PendingFeedbackContext.from_dict(serialized)

        assert restored.flow_id == original.flow_id
        assert restored.flow_class == original.flow_class
        assert restored.method_name == original.method_name
        assert restored.method_output == original.method_output
        assert restored.emit == original.emit
        assert restored.metadata == original.metadata


# HumanFeedbackPending Exception Tests


class TestHumanFeedbackPending:
    """Tests for HumanFeedbackPending exception."""

    def test_basic_exception(self) -> None:
        """Test creating basic pending exception."""
        context = PendingFeedbackContext(
            flow_id="exc-test",
            flow_class="test.Flow",
            method_name="method",
            method_output="output",
            message="message",
        )

        exc = HumanFeedbackPending(context=context)

        assert exc.context == context
        assert exc.callback_info == {}
        assert "exc-test" in str(exc)
        assert "method" in str(exc)

    def test_exception_with_callback_info(self) -> None:
        """Test pending exception with callback information."""
        context = PendingFeedbackContext(
            flow_id="callback-test",
            flow_class="test.Flow",
            method_name="method",
            method_output="output",
            message="message",
        )

        exc = HumanFeedbackPending(
            context=context,
            callback_info={
                "webhook_url": "https://example.com/webhook",
                "slack_thread": "123456",
            },
        )

        assert exc.callback_info["webhook_url"] == "https://example.com/webhook"
        assert exc.callback_info["slack_thread"] == "123456"

    def test_exception_with_custom_message(self) -> None:
        """Test pending exception with custom message."""
        context = PendingFeedbackContext(
            flow_id="msg-test",
            flow_class="test.Flow",
            method_name="method",
            method_output="output",
            message="message",
        )

        exc = HumanFeedbackPending(
            context=context,
            message="Custom pending message",
        )

        assert str(exc) == "Custom pending message"

    def test_exception_is_catchable(self) -> None:
        """Test that exception can be caught and handled."""
        context = PendingFeedbackContext(
            flow_id="catch-test",
            flow_class="test.Flow",
            method_name="method",
            method_output="output",
            message="message",
        )

        with pytest.raises(HumanFeedbackPending) as exc_info:
            raise HumanFeedbackPending(context=context)

        assert exc_info.value.context.flow_id == "catch-test"


# HumanFeedbackProvider Protocol Tests


class TestHumanFeedbackProvider:
    """Tests for HumanFeedbackProvider protocol."""

    def test_protocol_compliance_sync_provider(self) -> None:
        """Test that sync provider complies with protocol."""

        class SyncProvider:
            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                return "sync feedback"

        provider = SyncProvider()
        assert isinstance(provider, HumanFeedbackProvider)

    def test_protocol_compliance_async_provider(self) -> None:
        """Test that async provider complies with protocol."""

        class AsyncProvider:
            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                raise HumanFeedbackPending(context=context)

        provider = AsyncProvider()
        assert isinstance(provider, HumanFeedbackProvider)


# ConsoleProvider Tests


class TestConsoleProvider:
    """Tests for ConsoleProvider."""

    def test_provider_initialization(self) -> None:
        """Test console provider initialization."""
        provider = ConsoleProvider()
        assert provider.verbose is True

        quiet_provider = ConsoleProvider(verbose=False)
        assert quiet_provider.verbose is False



# SQLite Persistence Tests for Async Feedback


class TestSQLitePendingFeedback:
    """Tests for SQLite persistence with pending feedback."""

    def test_save_and_load_pending_feedback(self) -> None:
        """Test saving and loading pending feedback context."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            context = PendingFeedbackContext(
                flow_id="persist-test-123",
                flow_class="test.TestFlow",
                method_name="review",
                method_output={"data": "test"},
                message="Review this:",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

            state_data = {"counter": 10, "items": ["a", "b"]}

            persistence.save_pending_feedback(
                flow_uuid="persist-test-123",
                context=context,
                state_data=state_data,
            )

            result = persistence.load_pending_feedback("persist-test-123")

            assert result is not None
            loaded_state, loaded_context = result
            assert loaded_state["counter"] == 10
            assert loaded_state["items"] == ["a", "b"]
            assert loaded_context.flow_id == "persist-test-123"
            assert loaded_context.emit == ["approved", "rejected"]

    def test_load_nonexistent_pending_feedback(self) -> None:
        """Test loading pending feedback that doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            result = persistence.load_pending_feedback("nonexistent-id")
            assert result is None

    def test_clear_pending_feedback(self) -> None:
        """Test clearing pending feedback after resume."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            context = PendingFeedbackContext(
                flow_id="clear-test",
                flow_class="test.Flow",
                method_name="method",
                method_output="output",
                message="message",
            )

            persistence.save_pending_feedback(
                flow_uuid="clear-test",
                context=context,
                state_data={"key": "value"},
            )

            assert persistence.load_pending_feedback("clear-test") is not None

            persistence.clear_pending_feedback("clear-test")

            assert persistence.load_pending_feedback("clear-test") is None

    def test_replace_existing_pending_feedback(self) -> None:
        """Test that saving pending feedback replaces existing entry."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            flow_id = "replace-test"

            context1 = PendingFeedbackContext(
                flow_id=flow_id,
                flow_class="test.Flow",
                method_name="method1",
                method_output="output1",
                message="message1",
            )
            persistence.save_pending_feedback(
                flow_uuid=flow_id,
                context=context1,
                state_data={"version": 1},
            )

            context2 = PendingFeedbackContext(
                flow_id=flow_id,
                flow_class="test.Flow",
                method_name="method2",
                method_output="output2",
                message="message2",
            )
            persistence.save_pending_feedback(
                flow_uuid=flow_id,
                context=context2,
                state_data={"version": 2},
            )

            result = persistence.load_pending_feedback(flow_id)
            assert result is not None
            state, context = result
            assert state["version"] == 2
            assert context.method_name == "method2"


# Custom Async Provider Tests


class TestCustomAsyncProvider:
    """Tests for custom async providers."""

    def test_provider_raises_pending_exception(self) -> None:
        """Test that async provider raises HumanFeedbackPending."""

        class WebhookProvider:
            def __init__(self, webhook_url: str):
                self.webhook_url = webhook_url

            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                raise HumanFeedbackPending(
                    context=context,
                    callback_info={"url": f"{self.webhook_url}/{context.flow_id}"},
                )

        provider = WebhookProvider("https://example.com/api")
        context = PendingFeedbackContext(
            flow_id="webhook-test",
            flow_class="test.Flow",
            method_name="method",
            method_output="output",
            message="message",
        )
        mock_flow = MagicMock()

        with pytest.raises(HumanFeedbackPending) as exc_info:
            provider.request_feedback(context, mock_flow)

        assert exc_info.value.callback_info["url"] == (
            "https://example.com/api/webhook-test"
        )


# Flow.from_pending and resume Tests


class TestFlowResumeWithFeedback:
    """Tests for Flow.from_pending and resume."""

    def test_from_pending_uses_default_persistence(self) -> None:
        """Test that from_pending uses SQLiteFlowPersistence by default."""

        class TestFlow(Flow):
            @start()
            def begin(self):
                return "started"

        with pytest.raises(ValueError, match="No pending feedback found"):
            TestFlow.from_pending("nonexistent-id")

    def test_from_pending_raises_for_missing_flow(self) -> None:
        """Test that from_pending raises error for nonexistent flow."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                def begin(self):
                    return "started"

            with pytest.raises(ValueError, match="No pending feedback found"):
                TestFlow.from_pending("nonexistent-id", persistence)

    def test_from_pending_restores_state(self) -> None:
        """Test that from_pending correctly restores flow state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestState(BaseModel):
                id: str = "test-restore-123"
                counter: int = 0

            class TestFlow(Flow[TestState]):
                @start()
                def begin(self):
                    return "started"

            # Manually save pending feedback
            context = PendingFeedbackContext(
                flow_id="test-restore-123",
                flow_class="test.TestFlow",
                method_name="review",
                method_output="content",
                message="Review:",
            )
            persistence.save_pending_feedback(
                flow_uuid="test-restore-123",
                context=context,
                state_data={"id": "test-restore-123", "counter": 42},
            )

            flow = TestFlow.from_pending("test-restore-123", persistence)

            assert flow._pending_feedback_context is not None
            assert flow._pending_feedback_context.flow_id == "test-restore-123"
            assert flow._is_execution_resuming is True
            assert flow.state.counter == 42

    def test_suppressed_resume_emits_a_matched_lifecycle_pair(self) -> None:
        """A suppressed resume emits exactly one start and one finish.

        Both lifecycle events used to be gated on ``suppress_flow_events`` here,
        while the kickoff path emits them either way -- so a suppressed resume was
        invisible in flow telemetry. Ungating only the start would have been worse:
        a start with no terminal event breaks pairing in the other direction.

        The flag is not a gate for emission. It asks for console quiet -- see
        ``_flow_origin`` in ``events/event_listener.py``, which says so and notes it
        "can legitimately be set on a caller's own flow" -- and the listener already
        honours it wherever it prints.

        Counts are asserted exactly, and the resume is a real one that runs to
        completion, so neither an unpaired event nor a swallowed failure can pass.
        """
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.flow_events import (
            FlowFinishedEvent,
            FlowStartedEvent,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = SQLiteFlowPersistence(os.path.join(tmpdir, "flows.db"))

            class TestFlow(Flow):
                suppress_flow_events = True

                @start()
                @human_feedback(message="Review this:")
                def generate(self):
                    return "generated content"

                @listen(generate)
                def process(self, feedback_result):
                    return f"Processed: {feedback_result.feedback}"

            context = PendingFeedbackContext(
                flow_id="suppressed-resume-1",
                flow_class="test.TestFlow",
                method_name="generate",
                method_output="generated content",
                message="Review this:",
            )
            persistence.save_pending_feedback(
                flow_uuid="suppressed-resume-1",
                context=context,
                state_data={"id": "suppressed-resume-1"},
            )

            flow = TestFlow.from_pending("suppressed-resume-1", persistence)

            seen: list[str] = []
            original_emit = crewai_event_bus.emit

            def capture_emit(source, event):
                if isinstance(event, FlowStartedEvent):
                    seen.append("started")
                elif isinstance(event, FlowFinishedEvent):
                    seen.append("finished")
                return original_emit(source, event)

            with patch.object(crewai_event_bus, "emit", side_effect=capture_emit):
                result = flow.resume("looks good!")

            assert result is not None
            assert seen.count("started") == 1, (
                f"expected exactly one flow_started on a suppressed resume, got {seen}"
            )
            assert seen.count("finished") == 1, (
                f"expected exactly one flow_finished to pair with it, got {seen} -- "
                f"an unpaired event breaks started/finished pairing and every "
                f"duration built on it"
            )

    def test_resume_without_pending_raises_error(self) -> None:
        """Test that resume raises error without pending context."""

        class TestFlow(Flow):
            @start()
            def begin(self):
                return "started"

        flow = TestFlow()

        with pytest.raises(ValueError, match="No pending feedback context"):
            flow.resume("some feedback")

    def test_resume_from_async_context_raises_error(self) -> None:
        """Test that resume() raises RuntimeError when called from async context."""
        import asyncio

        class TestFlow(Flow):
            @start()
            def begin(self):
                return "started"

        async def call_resume_from_async():
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = os.path.join(tmpdir, "test.db")
                persistence = SQLiteFlowPersistence(db_path)

                context = PendingFeedbackContext(
                    flow_id="async-context-test",
                    flow_class="TestFlow",
                    method_name="begin",
                    method_output="output",
                    message="Review:",
                )
                persistence.save_pending_feedback(
                    flow_uuid="async-context-test",
                    context=context,
                    state_data={"id": "async-context-test"},
                )

                flow = TestFlow.from_pending("async-context-test", persistence)

                # This should raise RuntimeError because we're in an async context
                with pytest.raises(RuntimeError, match="cannot be called from within an async context"):
                    flow.resume("feedback")

        asyncio.run(call_resume_from_async())

    @pytest.mark.asyncio
    async def test_resume_async_direct(self) -> None:
        """Test resume_async() can be called directly in async context."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                @human_feedback(message="Review:")
                def generate(self):
                    return "content"

                @listen(generate)
                def process(self, result):
                    return f"processed: {result.feedback}"

            context = PendingFeedbackContext(
                flow_id="async-direct-test",
                flow_class="TestFlow",
                method_name="generate",
                method_output="content",
                message="Review:",
            )
            persistence.save_pending_feedback(
                flow_uuid="async-direct-test",
                context=context,
                state_data={"id": "async-direct-test"},
            )

            flow = TestFlow.from_pending("async-direct-test", persistence)

            with patch("crewai.flow.runtime.crewai_event_bus.emit"):
                result = await flow.resume_async("async feedback")

            assert flow.last_human_feedback is not None
            assert flow.last_human_feedback.feedback == "async feedback"

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_resume_basic(self, mock_emit: MagicMock) -> None:
        """Test basic resume functionality."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                @human_feedback(message="Review this:")
                def generate(self):
                    return "generated content"

                @listen(generate)
                def process(self, feedback_result):
                    return f"Processed: {feedback_result.feedback}"

            # Manually save pending feedback (simulating async pause)
            context = PendingFeedbackContext(
                flow_id="resume-test-123",
                flow_class="test.TestFlow",
                method_name="generate",
                method_output="generated content",
                message="Review this:",
            )
            persistence.save_pending_feedback(
                flow_uuid="resume-test-123",
                context=context,
                state_data={"id": "resume-test-123"},
            )

            flow = TestFlow.from_pending("resume-test-123", persistence)
            result = flow.resume("looks good!")

            assert flow.last_human_feedback is not None
            assert flow.last_human_feedback.feedback == "looks good!"
            assert flow.last_human_feedback.output == "generated content"

            assert persistence.load_pending_feedback("resume-test-123") is None

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_terminal_resume_without_emit_returns_feedback_result(
        self, mock_emit: MagicMock
    ) -> None:
        """Terminal resumed non-emit methods return the full feedback result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                @human_feedback(message="Review this:", metadata={"stage": "draft"})
                def generate(self):
                    return {"content": "generated content"}

            context = PendingFeedbackContext(
                flow_id="terminal-non-emit-test-123",
                flow_class="test.TestFlow",
                method_name="generate",
                method_output={"content": "generated content"},
                message="Review this:",
                metadata={"stage": "draft"},
            )
            persistence.save_pending_feedback(
                flow_uuid="terminal-non-emit-test-123",
                context=context,
                state_data={"id": "terminal-non-emit-test-123"},
            )

            flow = TestFlow.from_pending("terminal-non-emit-test-123", persistence)
            result = flow.resume("looks good!")

            assert isinstance(result, HumanFeedbackResult)
            assert result.output == {"content": "generated content"}
            assert result.feedback == "looks good!"
            assert result.outcome is None
            assert result.metadata == {"stage": "draft"}
            assert flow.method_outputs == [result]

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_resume_routing(self, mock_emit: MagicMock) -> None:
        """Test resume with routing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                result_path: str = ""

                @start()
                @human_feedback(
                    message="Approve?",
                    emit=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )
                def review(self):
                    return "content"

                @listen("approved")
                def handle_approved(self):
                    self.result_path = "approved"
                    return "Approved!"

                @listen("rejected")
                def handle_rejected(self):
                    self.result_path = "rejected"
                    return "Rejected!"

            context = PendingFeedbackContext(
                flow_id="route-test-123",
                flow_class="test.TestFlow",
                method_name="review",
                method_output="content",
                message="Approve?",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            persistence.save_pending_feedback(
                flow_uuid="route-test-123",
                context=context,
                state_data={"id": "route-test-123"},
            )

            flow = TestFlow.from_pending("route-test-123", persistence)

            with patch.object(flow, "_collapse_to_outcome", return_value="approved"):
                result = flow.resume("yes, this looks great")

            assert flow.last_human_feedback.outcome == "approved"
            assert flow.result_path == "approved"

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_terminal_resume_with_emit_returns_method_output(
        self, mock_emit: MagicMock
    ) -> None:
        """Terminal resumed emit methods return the original method output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)
            method_output = {"content": "original content", "status": "ready"}

            class TestFlow(Flow):
                @start()
                @human_feedback(
                    message="Approve?",
                    emit=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )
                def review(self):
                    return method_output

            context = PendingFeedbackContext(
                flow_id="terminal-route-test-123",
                flow_class="test.TestFlow",
                method_name="review",
                method_output=method_output,
                message="Approve?",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            persistence.save_pending_feedback(
                flow_uuid="terminal-route-test-123",
                context=context,
                state_data={"id": "terminal-route-test-123"},
            )

            flow = TestFlow.from_pending("terminal-route-test-123", persistence)

            with patch.object(flow, "_collapse_to_outcome", return_value="approved"):
                result = flow.resume("yes, this looks great")

            assert result == method_output
            assert flow.method_outputs == [method_output]
            assert flow.last_human_feedback.outcome == "approved"

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_resume_records_method_output_before_downstream_listeners(
        self, mock_emit: MagicMock
    ) -> None:
        """Downstream listeners can read outputs from the resumed method."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                @human_feedback(message="Review:")
                def review(self):
                    return "generated content"

                @listen(review)
                def downstream(self, result):
                    self.state["seen_outputs"] = self.method_outputs
                    return f"downstream:{result.output}"

            context = PendingFeedbackContext(
                flow_id="listener-output-test-123",
                flow_class="test.TestFlow",
                method_name="review",
                method_output="generated content",
                message="Review:",
            )
            persistence.save_pending_feedback(
                flow_uuid="listener-output-test-123",
                context=context,
                state_data={"id": "listener-output-test-123"},
            )

            flow = TestFlow.from_pending("listener-output-test-123", persistence)
            result = flow.resume("looks good")

            assert result == "downstream:generated content"
            assert len(flow.state["seen_outputs"]) == 1
            seen_output = flow.state["seen_outputs"][0]
            assert isinstance(seen_output, HumanFeedbackResult)
            assert seen_output.output == "generated content"
            assert seen_output.feedback == "looks good"


# Integration Tests with @human_feedback decorator


class TestAsyncHumanFeedbackIntegration:
    """Integration tests for async human feedback with decorator."""

    def test_decorator_with_provider_parameter(self) -> None:
        """Test that decorator accepts provider parameter."""

        class MockProvider:
            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                raise HumanFeedbackPending(context=context)

        class TestFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                provider=MockProvider(),
            )
            def review(self):
                return "content"

        flow = TestFlow()
        method = getattr(flow, "review")
        assert hasattr(method, "__human_feedback_config__")
        assert method.__human_feedback_config__.provider is not None

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_async_provider_pauses_flow(self, mock_emit: MagicMock) -> None:
        """Test that async provider pauses flow execution."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class PausingProvider:
                def __init__(self, persistence: SQLiteFlowPersistence):
                    self.persistence = persistence

                def request_feedback(
                    self, context: PendingFeedbackContext, flow: Flow
                ) -> str:
                    self.persistence.save_pending_feedback(
                        flow_uuid=context.flow_id,
                        context=context,
                        state_data=flow.state if isinstance(flow.state, dict) else flow.state.model_dump(),
                    )
                    raise HumanFeedbackPending(
                        context=context,
                        callback_info={"saved": True},
                    )

            class TestFlow(Flow):
                @start()
                @human_feedback(
                    message="Review:",
                    provider=PausingProvider(persistence),
                )
                def generate(self):
                    return "generated content"

            flow = TestFlow(persistence=persistence)

            # kickoff now returns HumanFeedbackPending instead of raising it
            result = flow.kickoff()

            assert isinstance(result, HumanFeedbackPending)
            assert result.callback_info["saved"] is True

            flow_id = result.context.flow_id

            persisted = persistence.load_pending_feedback(flow_id)
            assert persisted is not None

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_full_async_flow_cycle(self, mock_emit: MagicMock) -> None:
        """Test complete async flow: start -> pause -> resume."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            flow_id_holder: list[str] = []

            class SaveAndPauseProvider:
                def __init__(self, persistence: SQLiteFlowPersistence):
                    self.persistence = persistence

                def request_feedback(
                    self, context: PendingFeedbackContext, flow: Flow
                ) -> str:
                    flow_id_holder.append(context.flow_id)
                    self.persistence.save_pending_feedback(
                        flow_uuid=context.flow_id,
                        context=context,
                        state_data=flow.state if isinstance(flow.state, dict) else flow.state.model_dump(),
                    )
                    raise HumanFeedbackPending(context=context)

            class ReviewFlow(Flow):
                processed_feedback: str = ""

                @start()
                @human_feedback(
                    message="Review this content:",
                    provider=SaveAndPauseProvider(persistence),
                )
                def generate(self):
                    return "AI generated content"

                @listen(generate)
                def process(self, feedback_result):
                    self.processed_feedback = feedback_result.feedback
                    return f"Final: {feedback_result.feedback}"

            flow1 = ReviewFlow(persistence=persistence)
            result = flow1.kickoff()

            # kickoff now returns HumanFeedbackPending instead of raising it
            assert isinstance(result, HumanFeedbackPending)
            assert len(flow_id_holder) == 1
            paused_flow_id = flow_id_holder[0]

            flow2 = ReviewFlow.from_pending(paused_flow_id, persistence)
            result = flow2.resume("This is my feedback")

            assert flow2.last_human_feedback.feedback == "This is my feedback"
            assert flow2.processed_feedback == "This is my feedback"


# Edge Case Tests


class TestAutoPersistence:
    """Tests for automatic persistence when no persistence is provided."""

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_auto_persistence_when_none_provided(self, mock_emit: MagicMock) -> None:
        """Test that persistence is auto-created when HumanFeedbackPending is raised."""

        class PausingProvider:
            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                raise HumanFeedbackPending(
                    context=context,
                    callback_info={"paused": True},
                )

        class TestFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                provider=PausingProvider(),
            )
            def generate(self):
                return "content"

        flow = TestFlow()
        assert flow.persistence is None

        # kickoff should auto-create persistence when HumanFeedbackPending is raised
        result = flow.kickoff()

        assert isinstance(result, HumanFeedbackPending)

        # Persistence should have been auto-created
        assert flow.persistence is not None

        flow_id = result.context.flow_id
        loaded = flow.persistence.load_pending_feedback(flow_id)
        assert loaded is not None


class TestCollapseToOutcomeJsonParsing:
    """Tests for _collapse_to_outcome JSON parsing edge cases."""

    def test_json_string_response_is_parsed(self) -> None:
        """Test that JSON string response from LLM is correctly parsed."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            # Simulate LLM returning JSON string (the bug we fixed)
            mock_llm.call.return_value = '{"outcome": "approved"}'
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="I approve this",
                outcomes=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

        assert result == "approved"

    def test_plain_string_response_is_matched(self) -> None:
        """Test that plain string response is correctly matched."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            # Simulate LLM returning plain outcome string
            mock_llm.call.return_value = "rejected"
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="This is not good",
                outcomes=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

        assert result == "rejected"

    def test_invalid_json_falls_back_to_matching(self) -> None:
        """Test that invalid JSON falls back to string matching."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.return_value = "{invalid json but says approved"
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="looks good",
                outcomes=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

        assert result == "approved"

    def test_json_without_outcome_raises(self) -> None:
        """Parsed JSON missing a usable outcome fails closed."""
        from crewai.flow.human_feedback import HumanFeedbackCollapseError

        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.return_value = '{"foo": "bar"}'
            MockLLM.return_value = mock_llm

            with pytest.raises(HumanFeedbackCollapseError, match="Could not match"):
                flow._collapse_to_outcome(
                    feedback="looks good",
                    outcomes=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )

    def test_non_object_json_does_not_attribute_error(self) -> None:
        """JSON that is not an object is matched as raw text, not parsed.get."""
        from crewai.flow.human_feedback import HumanFeedbackCollapseError

        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.return_value = "null"
            MockLLM.return_value = mock_llm

            with pytest.raises(HumanFeedbackCollapseError, match="Could not match"):
                flow._collapse_to_outcome(
                    feedback="looks good",
                    outcomes=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )

    def test_llm_exception_falls_back_to_simple_prompting(self) -> None:
        """Test that LLM exception triggers fallback to simple prompting."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            # First call raises, second call succeeds (fallback)
            mock_llm.call.side_effect = [
                Exception("Structured output failed"),
                "approved",
            ]
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="I approve",
                outcomes=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

        assert result == "approved"
        # Verify it was called twice (initial + fallback)
        assert mock_llm.call.call_count == 2


class TestLLMObjectPreservedInContext:
    """Tests that BaseLLM objects have their model string preserved in PendingFeedbackContext."""

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_basellm_object_model_string_survives_roundtrip(self, mock_emit: MagicMock) -> None:
        """Test that when llm is a BaseLLM object, its model string is stored in context
        so that outcome collapsing works after async pause/resume.

        This is the exact bug: locally the sync path keeps the LLM object in memory,
        but in production the async path serializes the context and the LLM object was
        discarded (stored as None), causing resume to skip classification and always
        fall back to emit[0].
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            from crewai.llm import LLM
            mock_llm_obj = LLM(
                model="llama3",
                provider="ollama",
                base_url="http://localhost:11434",
            )

            class PausingProvider:
                def __init__(self, persistence: SQLiteFlowPersistence):
                    self.persistence = persistence
                    self.captured_context: PendingFeedbackContext | None = None

                def request_feedback(
                    self, context: PendingFeedbackContext, flow: Flow
                ) -> str:
                    self.captured_context = context
                    self.persistence.save_pending_feedback(
                        flow_uuid=context.flow_id,
                        context=context,
                        state_data=flow.state if isinstance(flow.state, dict) else flow.state.model_dump(),
                    )
                    raise HumanFeedbackPending(context=context)

            provider = PausingProvider(persistence)

            class TestFlow(Flow):
                result_path: str = ""

                @start()
                @human_feedback(
                    message="Approve?",
                    emit=["needs_changes", "approved"],
                    llm=mock_llm_obj,
                    default_outcome="approved",
                    provider=provider,
                )
                def review(self):
                    return "content for review"

                @listen("approved")
                def handle_approved(self):
                    self.result_path = "approved"
                    return "Approved!"

                @listen("needs_changes")
                def handle_changes(self):
                    self.result_path = "needs_changes"
                    return "Changes needed"

            flow1 = TestFlow(persistence=persistence)
            result = flow1.kickoff()
            assert isinstance(result, HumanFeedbackPending)

            assert provider.captured_context is not None
            assert isinstance(provider.captured_context.llm, dict)
            assert provider.captured_context.llm["model"] == "ollama/llama3"

            flow_id = result.context.flow_id
            loaded = persistence.load_pending_feedback(flow_id)
            assert loaded is not None
            _, loaded_context = loaded
            assert isinstance(loaded_context.llm, dict)
            assert loaded_context.llm["model"] == "ollama/llama3"

            flow2 = TestFlow.from_pending(flow_id, persistence)
            assert flow2._pending_feedback_context is not None
            assert isinstance(flow2._pending_feedback_context.llm, dict)
            assert flow2._pending_feedback_context.llm["model"] == "ollama/llama3"

            with patch.object(flow2, "_collapse_to_outcome", return_value="approved") as mock_collapse:
                flow2.resume("this looks good, proceed!")

            # The key assertion: _collapse_to_outcome was called (not skipped due to llm=None)
            mock_collapse.assert_called_once()
            call_kwargs = mock_collapse.call_args
            assert call_kwargs.kwargs["feedback"] == "this looks good, proceed!"
            assert call_kwargs.kwargs["outcomes"] == ["needs_changes", "approved"]
            # LLM should be a live object (from _human_feedback_llm) or reconstructed, not None
            assert call_kwargs.kwargs["llm"] is not None
            assert getattr(call_kwargs.kwargs["llm"], "model", None) == "llama3"
            assert flow2.last_human_feedback.outcome == "approved"
            assert flow2.result_path == "approved"

    def test_string_llm_still_works(self) -> None:
        """Test that passing llm as a string still works correctly."""
        context = PendingFeedbackContext(
            flow_id="str-llm-test",
            flow_class="test.Flow",
            method_name="review",
            method_output="output",
            message="Review:",
            emit=["approved", "rejected"],
            llm="gpt-4o-mini",
        )

        serialized = context.to_dict()
        restored = PendingFeedbackContext.from_dict(serialized)
        assert restored.llm == "gpt-4o-mini"

    def test_none_llm_when_no_model_attr(self) -> None:
        """Test that llm is None when object has no model attribute."""
        from crewai.flow.human_feedback import _serialize_llm_for_context

        mock_obj = MagicMock(spec=[])
        assert _serialize_llm_for_context(mock_obj) is None

    def test_provider_prefix_added_to_bare_model(self) -> None:
        """Test that provider prefix is added when model has no slash."""
        from crewai.flow.human_feedback import _serialize_llm_for_context
        from crewai.llm import LLM

        llm = LLM(
            model="llama3",
            provider="ollama",
            base_url="http://localhost:11434",
        )
        result = _serialize_llm_for_context(llm)
        assert isinstance(result, dict)
        assert result["model"] == "ollama/llama3"

    def test_provider_prefix_not_doubled_when_already_present(self) -> None:
        """Test that provider prefix is not added when model already has a slash."""
        from crewai.flow.human_feedback import _serialize_llm_for_context
        from crewai.llm import LLM

        llm = LLM(model="ollama/llama3", base_url="http://localhost:11434")
        result = _serialize_llm_for_context(llm)
        assert isinstance(result, dict)
        assert result["model"] == "ollama/llama3"

    def test_no_provider_attr_falls_back_to_bare_model(self) -> None:
        """Test that objects without to_config_dict fall back to model string."""
        from crewai.flow.human_feedback import _serialize_llm_for_context

        mock_obj = MagicMock(spec=[])
        mock_obj.model = "gpt-4o-mini"
        assert _serialize_llm_for_context(mock_obj) == "gpt-4o-mini"


class TestAsyncHumanFeedbackEdgeCases:
    """Edge case tests for async human feedback."""

    def test_pending_context_with_complex_output(self) -> None:
        """Test context with complex nested output."""
        complex_output = {
            "items": [{"id": 1, "name": "Item 1"}, {"id": 2, "name": "Item 2"}],
            "metadata": {"total": 2, "page": 1},
            "nested": {"deep": {"value": "test"}},
        }

        context = PendingFeedbackContext(
            flow_id="complex-test",
            flow_class="test.Flow",
            method_name="method",
            method_output=complex_output,
            message="Review:",
        )

        # Serialize and deserialize
        serialized = context.to_dict()
        json_str = json.dumps(serialized)
        restored = PendingFeedbackContext.from_dict(json.loads(json_str))

        assert restored.method_output == complex_output

    def test_empty_feedback_uses_default_outcome(self) -> None:
        """Test that empty feedback uses default outcome during resume."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                def generate(self):
                    return "content"

            context = PendingFeedbackContext(
                flow_id="default-test",
                flow_class="test.Flow",
                method_name="generate",
                method_output="content",
                message="Review:",
                emit=["approved", "rejected"],
                default_outcome="approved",
                llm="gpt-4o-mini",
            )
            persistence.save_pending_feedback(
                flow_uuid="default-test",
                context=context,
                state_data={"id": "default-test"},
            )

            flow = TestFlow.from_pending("default-test", persistence)

            with patch("crewai.flow.runtime.crewai_event_bus.emit"):
                result = flow.resume("")

            assert flow.last_human_feedback.outcome == "approved"

    def test_resume_without_feedback_uses_default(self) -> None:
        """Test that resume() can be called without feedback argument."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                def step(self):
                    return "output"

            context = PendingFeedbackContext(
                flow_id="no-feedback-test",
                flow_class="TestFlow",
                method_name="step",
                method_output="test output",
                message="Review:",
                emit=["approved", "rejected"],
                default_outcome="approved",
                llm="gpt-4o-mini",
            )
            persistence.save_pending_feedback(
                flow_uuid="no-feedback-test",
                context=context,
                state_data={"id": "no-feedback-test"},
            )

            flow = TestFlow.from_pending("no-feedback-test", persistence)

            with patch("crewai.flow.runtime.crewai_event_bus.emit"):
                result = flow.resume()

            assert flow.last_human_feedback.outcome == "approved"
            assert flow.last_human_feedback.feedback == ""




class TestResumeLLMFromSerializedContext:
    """Resume rebuilds the collapse LLM from the serialized context alone."""

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_resume_builds_llm_from_serialized_context(
        self, mock_emit: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                @human_feedback(
                    message="Approve?",
                    emit=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )
                def review(self):
                    return "content"

            context = PendingFeedbackContext(
                flow_id="fallback-test",
                flow_class="TestFlow",
                method_name="review",
                method_output="content",
                message="Approve?",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            persistence.save_pending_feedback(
                flow_uuid="fallback-test",
                context=context,
                state_data={"id": "fallback-test"},
            )

            flow = TestFlow.from_pending("fallback-test", persistence)

            captured_llm = []

            def capture_llm(feedback, outcomes, llm):
                captured_llm.append(llm)
                return "approved"

            with patch.object(flow, "_collapse_to_outcome", side_effect=capture_llm):
                flow.resume("looks good!")

            assert len(captured_llm) == 1
            from crewai.llms.base_llm import BaseLLM as BaseLLMClass
            assert isinstance(captured_llm[0], BaseLLMClass)
            assert captured_llm[0].model == "gpt-4o-mini"


# Several resumes of one review


class _PauseProvider:
    def request_feedback(self, context: PendingFeedbackContext, flow: Flow) -> str:
        raise HumanFeedbackPending(context=context)


class _DefaultClaimPersistence(SQLiteFlowPersistence):
    claim_pending_feedback = FlowPersistence.claim_pending_feedback


class TestOneResumePerReview:
    """Several resumes can load the same review, and one of them continues the flow."""

    @pytest.fixture
    def persistence(
        self, tmp_path: Path, request: pytest.FixtureRequest
    ) -> SQLiteFlowPersistence:
        backend = getattr(request, "param", SQLiteFlowPersistence)
        return backend(str(tmp_path / "flows.db"))

    @pytest.fixture
    def sent(self) -> list[str]:
        return []

    @pytest.fixture
    def load(
        self, persistence: SQLiteFlowPersistence, sent: list[str]
    ) -> Callable[[], Flow]:
        """Pause a flow on its first review, and return a loader of that review."""

        @persist()
        class MailFlow(Flow):
            @start()
            @human_feedback(message="Send it?", provider=_PauseProvider())
            def draft(self):
                return "mail"

            @listen(draft)
            @human_feedback(message="Archive it?", provider=_PauseProvider())
            def send(self, review):
                sent.append(review.feedback)
                return "sent"

        pending = MailFlow(persistence=persistence).kickoff()
        return lambda: MailFlow.from_pending(pending.context.flow_id, persistence)

    @pytest.mark.asyncio
    async def test_two_resumes_in_one_event_loop(self, load, sent) -> None:
        outcomes = await asyncio.gather(
            load().resume_async("yes"),
            load().resume_async("yes"),
            return_exceptions=True,
        )

        assert sent == ["yes"]
        assert {type(o) for o in outcomes} == {HumanFeedbackPending, ValueError}

    def test_two_resumes_in_threads(self, load, sent) -> None:
        flows = [load(), load()]
        together = threading.Barrier(len(flows))

        def resume(flow: Flow) -> Any:
            together.wait()
            return flow.resume("yes")

        with ThreadPoolExecutor(len(flows)) as pool:
            errors = [f.exception() for f in [pool.submit(resume, f) for f in flows]]

        assert sent == ["yes"]
        assert {type(e) for e in errors} == {type(None), ValueError}

    @pytest.mark.asyncio
    async def test_two_resumes_of_one_instance(self, persistence, monkeypatch) -> None:
        """The step that runs reads the accepted reply, never the refused one."""
        ran: list[tuple[str, str]] = []
        step_ran = asyncio.Event()

        class RouteFlow(Flow):
            @start()
            @human_feedback(
                message="Send it?",
                emit=["approved", "rejected"],
                provider=_PauseProvider(),
            )
            def draft(self):
                return "mail"

            @listen("approved")
            async def send(self, review):
                ran.append(("send", self.last_human_feedback.feedback))
                step_ran.set()

            @listen("rejected")
            async def drop(self, review):
                ran.append(("drop", self.last_human_feedback.feedback))
                step_ran.set()

        claim = SQLiteFlowPersistence.claim_pending_feedback

        async def refuse_after_the_step(*args: Any) -> bool:
            accepted = await claim(*args)
            if not accepted:
                await asyncio.wait_for(step_ran.wait(), 10)
            return accepted

        monkeypatch.setattr(
            SQLiteFlowPersistence, "claim_pending_feedback", refuse_after_the_step
        )
        pending = await RouteFlow(persistence=persistence).kickoff_async()
        flow = RouteFlow.from_pending(pending.context.flow_id, persistence)

        outcomes = await asyncio.gather(
            flow.resume_async("approved"),
            flow.resume_async("rejected"),
            return_exceptions=True,
        )

        assert ran in ([("send", "approved")], [("drop", "rejected")])
        assert [type(o) for o in outcomes].count(ValueError) == 1
        assert [r.feedback for r in flow.human_feedback_history] == [ran[0][1]]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "persistence", [SQLiteFlowPersistence, _DefaultClaimPersistence], indirect=True
    )
    async def test_late_reply_does_not_answer_the_next_review(
        self, load, sent, persistence, monkeypatch
    ) -> None:
        """The second call of one instance is held until the first is at the next pause."""
        flow = load()
        paused_again = asyncio.Event()
        calls = itertools.count(1)
        open_scope = Flow._open_flow_scope

        async def hold_the_second_call(self: Flow, *args: Any) -> None:
            if next(calls) == 2:
                await asyncio.wait_for(paused_again.wait(), 10)
            await open_scope(self, *args)

        monkeypatch.setattr(Flow, "_open_flow_scope", hold_the_second_call)
        first = asyncio.create_task(flow.resume_async("yes"))
        second = asyncio.create_task(flow.resume_async("yes"))
        pending = await first
        paused_again.set()

        with pytest.raises(ValueError, match="no longer pending"):
            await second
        assert sent == ["yes"]
        _, context = persistence.load_pending_feedback(pending.context.flow_id)
        assert context.method_name == "send"

    def test_refused_resume_leaves_the_next_review_and_the_state(
        self, load, sent, persistence
    ) -> None:
        first, second = load(), load()
        pending = first.resume("yes")
        flow_id = pending.context.flow_id
        saved = persistence.list_state_history(flow_id)

        with pytest.raises(ValueError, match="no longer pending"):
            second.resume("yes")

        assert sent == ["yes"]
        assert persistence.load_pending_feedback(flow_id)[1].method_name == "send"
        assert persistence.list_state_history(flow_id) == saved

    def test_refused_resume_saves_no_state_after_the_listeners(
        self, load, persistence, monkeypatch
    ) -> None:
        """The call that deletes the review waits for a save that already started."""
        flows = [load(), load()]
        second_save, go_on = threading.Event(), threading.Event()
        locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        saves = itertools.count(1)
        save_state = SQLiteFlowPersistence.save_state

        @contextmanager
        def lock(name: str) -> Iterator[None]:
            if not locks[name].acquire(blocking=False):
                if second_save.is_set():
                    go_on.set()
                locks[name].acquire()
            try:
                yield
            finally:
                locks[name].release()
            if name.endswith(":claim"):
                second_save.wait(10)

        def hold_the_second_save(*args: Any, **kwargs: Any) -> None:
            if next(saves) == 2:
                second_save.set()
                go_on.wait(10)
            save_state(*args, **kwargs)

        monkeypatch.setattr("crewai.flow.persistence.sqlite.store_lock", lock)
        monkeypatch.setattr(SQLiteFlowPersistence, "save_state", hold_the_second_save)

        with ThreadPoolExecutor(len(flows)) as pool:
            resumes = [pool.submit(flow.resume, "yes") for flow in flows]
            for resume in resumes:
                resume.add_done_callback(lambda _: go_on.set())

        assert {type(r.exception()) for r in resumes} == {type(None), ValueError}
        history = persistence.list_state_history(flows[0].flow_id)
        assert history[-1].method_name == "send"

    def test_failed_save_leaves_the_review_pending(self, load, sent) -> None:
        flow = load()
        with (
            patch.object(
                SQLiteFlowPersistence,
                "_save_state_sql",
                side_effect=sqlite3.OperationalError("database is locked"),
            ),
            pytest.raises(RuntimeError, match="database is locked"),
        ):
            flow.resume("yes")

        assert sent == []
        assert "draft" not in flow._completed_methods
        flow.resume("yes")
        assert sent == ["yes"]
        assert "draft" in flow._completed_methods
        assert [r.feedback for r in flow.human_feedback_history] == ["yes"]

    @pytest.mark.asyncio
    async def test_resume_cancelled_during_the_save_leaves_the_review_pending(
        self, load, sent, monkeypatch
    ) -> None:
        saving, go_on = threading.Event(), threading.Event()
        save_state = SQLiteFlowPersistence.save_state

        def slow_save(*args: Any, **kwargs: Any) -> None:
            saving.set()
            go_on.wait(10)
            save_state(*args, **kwargs)

        monkeypatch.setattr(SQLiteFlowPersistence, "save_state", slow_save)
        call = asyncio.create_task(load().resume_async("yes"))
        await asyncio.to_thread(saving.wait, 10)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        go_on.set()
        await asyncio.get_running_loop().shutdown_default_executor()

        assert sent == []
        assert load().pending_feedback.method_name == "draft"

    @pytest.mark.parametrize("requested_at", [None, "2026-12-01 10:00:00"])
    def test_review_with_another_date_format_resumes(
        self, load, sent, persistence, requested_at
    ) -> None:
        """`from_dict()` reads a row without a date, and a date with a space."""
        with sqlite3.connect(persistence.db_path) as conn:
            conn.execute(
                "UPDATE pending_feedback"
                " SET context_json = json_set(context_json, '$.requested_at', ?)",
                (requested_at,),
            )

        load().resume("yes")

        assert sent == ["yes"]

    def test_sqlite_subclass_with_its_own_pending_store_resumes(
        self, tmp_path, load, sent, persistence
    ) -> None:
        class OwnStore(SQLiteFlowPersistence):
            pending: dict[str, Any] = {}

            def load_pending_feedback(self, flow_uuid) -> Any:
                return self.pending.get(flow_uuid)

            def clear_pending_feedback(self, flow_uuid) -> None:
                del self.pending[flow_uuid]

        flow_id = load().flow_id
        own = OwnStore(str(tmp_path / "own.db"))
        own.pending[flow_id] = persistence.load_pending_feedback(flow_id)

        type(load()).from_pending(flow_id, own).resume("yes")

        assert sent == ["yes"]
        assert own.pending == {}

    def test_backend_without_a_claim_saves_and_then_clears(self) -> None:
        class DictPersistence(FlowPersistence):
            pending: dict[str, Any] = {}
            calls: list[str] = []

            def init_db(self) -> None: ...

            def save_state(self, flow_uuid, method_name, state_data) -> None:
                self.calls.append(f"save {method_name}")

            def load_state(self, flow_uuid) -> None: ...

            def save_pending_feedback(self, flow_uuid, context, state_data) -> None:
                self.pending[flow_uuid] = (state_data, context)

            def load_pending_feedback(self, flow_uuid) -> Any:
                return self.pending.get(flow_uuid)

            def clear_pending_feedback(self, flow_uuid) -> None:
                self.calls.append("clear")
                del self.pending[flow_uuid]

        @persist()
        class ReviewFlow(Flow):
            @start()
            @human_feedback(message="Send it?", provider=_PauseProvider())
            def draft(self):
                return "mail"

            @listen(draft)
            def send(self, review):
                return f"sent after {review.feedback}"

        persistence = DictPersistence()
        flow_id = ReviewFlow(persistence=persistence).kickoff().context.flow_id

        flow = ReviewFlow.from_pending(flow_id, persistence)

        assert flow.resume("yes") == "sent after yes"
        assert persistence.calls == ["save draft", "clear", "save send"]


# learn=True on resumed feedback


def _pause(tmpdir: str, flow_cls: type[Flow], flow_id: str, **context: Any) -> Flow:
    """Persist a pending review for ``flow_cls.draft`` and restore it, as AMP does."""
    persistence = SQLiteFlowPersistence(os.path.join(tmpdir, "flows.db"))
    persistence.save_pending_feedback(
        flow_uuid=flow_id,
        context=PendingFeedbackContext(
            flow_id=flow_id,
            flow_class=f"test.{flow_cls.__name__}",
            method_name="draft",
            method_output="reviewed draft",
            message="Review:",
            llm="gpt-4o-mini",
            **context,
        ),
        state_data={"id": flow_id},
    )
    flow = flow_cls.from_pending(flow_id, persistence)
    flow.memory = MagicMock()
    flow.memory.recall.return_value = []
    return flow


def _distill_llm(*responses: Any) -> MagicMock:
    llm = MagicMock()
    llm.supports_function_calling.return_value = True
    llm.call.side_effect = list(responses)
    return llm


class TestLearnOnResume:
    """A reply that resumes a paused flow teaches lessons like an in-run reply."""

    def test_resume_stores_lessons_distilled_from_the_reply(self) -> None:
        from crewai.flow.human_feedback import DistilledLessons

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, LearnFlow, "learn-resume-1")
            llm = _distill_llm(DistilledLessons(lessons=["Cite a source for every claim"]))
            with patch("crewai.llm.LLM", return_value=llm):
                flow.resume("Always cite your sources")

        flow.memory.remember_many.assert_called_once_with(
            ["Cite a source for every claim"], source="hitl"
        )
        distill_prompt = llm.call.call_args.args[0][1]["content"]
        assert "reviewed draft" in distill_prompt
        assert "Always cite your sources" in distill_prompt
        assert flow.last_human_feedback.feedback == "Always cite your sources"

    def test_resume_async_stores_lessons(self) -> None:
        import asyncio

        from crewai.flow.human_feedback import DistilledLessons

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, LearnFlow, "learn-resume-async")
            llm = _distill_llm(DistilledLessons(lessons=["Keep intros under 50 words"]))
            with patch("crewai.llm.LLM", return_value=llm):
                asyncio.run(flow.resume_async("The intro is too long"))

        flow.memory.remember_many.assert_called_once_with(
            ["Keep intros under 50 words"], source="hitl"
        )

    def test_resume_routes_on_the_reply_and_stores_lessons(self) -> None:
        from crewai.flow.human_feedback import DistilledLessons

        class RoutedFlow(Flow):
            published: str = ""

            @start()
            @human_feedback(
                message="Review:",
                emit=["approved", "needs_revision"],
                llm="gpt-4o-mini",
                learn=True,
            )
            def draft(self):
                return "draft"

            @listen("approved")
            def publish(self):
                self.published = self.last_human_feedback.output

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(
                tmpdir, RoutedFlow, "learn-resume-emit", emit=["approved", "needs_revision"]
            )
            llm = _distill_llm(DistilledLessons(lessons=["Prefer active voice"]))
            with (
                patch.object(flow, "_collapse_to_outcome", return_value="approved"),
                patch("crewai.llm.LLM", return_value=llm),
            ):
                flow.resume("Approved, but prefer active voice next time")

        assert flow.published == "reviewed draft"
        flow.memory.remember_many.assert_called_once_with(
            ["Prefer active voice"], source="hitl"
        )

    def test_resume_stores_lessons_under_the_configured_source(self) -> None:
        from crewai.flow.human_feedback import DistilledLessons

        class SourcedFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                llm="gpt-4o-mini",
                learn=True,
                learn_source="editorial",
            )
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, SourcedFlow, "learn-resume-source")
            llm = _distill_llm(DistilledLessons(lessons=["Use the house style guide"]))
            with patch("crewai.llm.LLM", return_value=llm):
                flow.resume("Follow the house style")

        assert flow.memory.remember_many.call_args.kwargs == {"source": "editorial"}

    def test_resume_with_empty_reply_stores_nothing(self) -> None:
        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, LearnFlow, "learn-resume-empty")
            llm = _distill_llm()
            with patch("crewai.llm.LLM", return_value=llm):
                flow.resume("")

        llm.call.assert_not_called()
        flow.memory.remember_many.assert_not_called()

    def test_resume_without_learn_leaves_memory_untouched(self) -> None:
        class PlainFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini")
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, PlainFlow, "learn-resume-off")
            llm = _distill_llm()
            with patch("crewai.llm.LLM", return_value=llm):
                flow.resume("Always cite your sources")

        llm.call.assert_not_called()
        flow.memory.remember_many.assert_not_called()

    def test_failed_distillation_still_completes_the_resume(self) -> None:
        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, LearnFlow, "learn-resume-lenient")
            llm = _distill_llm(RuntimeError("distillation model unavailable"))
            with patch("crewai.llm.LLM", return_value=llm):
                flow.resume("Always cite your sources")

        assert flow.last_human_feedback.feedback == "Always cite your sources"
        flow.memory.remember_many.assert_not_called()

    def test_strict_distillation_failure_can_be_retried_cleanly(self) -> None:
        class StrictFlow(Flow):
            @start()
            @human_feedback(
                message="Review:", llm="gpt-4o-mini", learn=True, learn_strict=True
            )
            def draft(self):
                return "draft"

        from crewai.flow.human_feedback import DistilledLessons

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, StrictFlow, "learn-resume-strict")
            llm = _distill_llm(
                RuntimeError("distillation model unavailable"),
                DistilledLessons(lessons=["Cite a source for every claim"]),
            )
            with patch("crewai.llm.LLM", return_value=llm):
                with pytest.raises(
                    RuntimeError, match="distillation model unavailable"
                ):
                    flow.resume("Always cite your sources")

                assert (
                    flow.persistence.load_pending_feedback("learn-resume-strict")
                    is not None
                )
                assert flow.human_feedback_history == []
                assert flow.last_human_feedback is None
                flow.memory.remember_many.assert_not_called()

                flow.resume("Always cite your sources")

        assert [r.feedback for r in flow.human_feedback_history] == [
            "Always cite your sources"
        ]
        flow.memory.remember_many.assert_called_once_with(
            ["Cite a source for every claim"], source="hitl"
        )

    def test_retry_after_a_failed_completion_offers_the_lessons_again(self) -> None:
        # Lessons are stored before the review is durably completed, which strict
        # mode needs, so a retry after a later persistence failure stores them again
        # and memory consolidation absorbs the repeat.
        from crewai.flow.human_feedback import DistilledLessons

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def draft(self):
                return "draft"

        lesson = ["Cite a source for every claim"]
        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, LearnFlow, "learn-resume-retry")
            persistence = flow.persistence
            with (
                patch(
                    "crewai.llm.LLM",
                    return_value=_distill_llm(DistilledLessons(lessons=lesson)),
                ),
                patch.object(
                    SQLiteFlowPersistence,
                    "claim_pending_feedback",
                    side_effect=RuntimeError("database is locked"),
                ),
                pytest.raises(RuntimeError, match="database is locked"),
            ):
                flow.resume("Always cite your sources")

            flow.memory.remember_many.assert_called_once_with(lesson, source="hitl")
            assert persistence.load_pending_feedback("learn-resume-retry") is not None

            retried = LearnFlow.from_pending("learn-resume-retry", persistence)
            retried.memory = MagicMock()
            with patch(
                "crewai.llm.LLM",
                return_value=_distill_llm(DistilledLessons(lessons=lesson)),
            ):
                retried.resume("Always cite your sources")

            retried.memory.remember_many.assert_called_once_with(lesson, source="hitl")
            assert persistence.load_pending_feedback("learn-resume-retry") is None

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_resumed_pydantic_output_arrives_as_a_dict(self, mock_emit: MagicMock) -> None:
        # The pending review is persisted as JSON, so the docs and the
        # HumanFeedbackResult.output docstring say a model comes back as a dict.
        class Draft(BaseModel):
            title: str

        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = SQLiteFlowPersistence(os.path.join(tmpdir, "flows.db"))

            class PauseProvider:
                def request_feedback(
                    self, context: PendingFeedbackContext, flow: Flow
                ) -> str:
                    persistence.save_pending_feedback(
                        flow_uuid=context.flow_id,
                        context=context,
                        state_data=flow.state
                        if isinstance(flow.state, dict)
                        else flow.state.model_dump(),
                    )
                    raise HumanFeedbackPending(context=context)

            class DraftFlow(Flow):
                @start()
                @human_feedback(message="Review:", provider=PauseProvider())
                def draft(self):
                    return Draft(title="Launch day")

            pending = DraftFlow(persistence=persistence).kickoff()
            assert isinstance(pending.context.method_output, Draft)

            resumed = DraftFlow.from_pending(pending.context.flow_id, persistence)
            resumed.resume("looks good")

        assert resumed.last_human_feedback.output == {"title": "Launch day"}

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_reply_after_a_paused_kickoff_is_learned(self, mock_emit: MagicMock) -> None:
        from crewai.flow.human_feedback import DistilledLessons

        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = SQLiteFlowPersistence(os.path.join(tmpdir, "flows.db"))

            class EmailProvider:
                def request_feedback(
                    self, context: PendingFeedbackContext, flow: Flow
                ) -> str:
                    persistence.save_pending_feedback(
                        flow_uuid=context.flow_id,
                        context=context,
                        state_data=flow.state
                        if isinstance(flow.state, dict)
                        else flow.state.model_dump(),
                    )
                    raise HumanFeedbackPending(context=context)

            class ReviewFlow(Flow):
                @start()
                @human_feedback(
                    message="Review:",
                    llm="gpt-4o-mini",
                    learn=True,
                    provider=EmailProvider(),
                )
                def draft(self):
                    return "first draft"

            paused = ReviewFlow(persistence=persistence)
            paused.memory = MagicMock()
            paused.memory.recall.return_value = []
            pending = paused.kickoff()
            assert isinstance(pending, HumanFeedbackPending)
            paused.memory.remember_many.assert_not_called()

            resumed = ReviewFlow.from_pending(pending.context.flow_id, persistence)
            resumed.memory = MagicMock()
            llm = _distill_llm(DistilledLessons(lessons=["Lead with the customer outcome"]))
            with patch("crewai.llm.LLM", return_value=llm):
                resumed.resume("Lead with what the customer gets")

        resumed.memory.remember_many.assert_called_once_with(
            ["Lead with the customer outcome"], source="hitl"
        )
        assert "first draft" in llm.call.call_args.args[0][1]["content"]


# answer_in_chat on the pending context


class TestPendingContextAnswerInChat:
    """The paused flow's context tells a host whether chat may answer it."""

    def test_flag_survives_persistence(self) -> None:
        context = PendingFeedbackContext(
            flow_id="chat-1",
            flow_class="test.Flow",
            method_name="review",
            method_output="draft",
            message="Approve?",
            answer_in_chat=True,
        )

        restored = PendingFeedbackContext.from_dict(
            json.loads(json.dumps(context.to_dict()))
        )

        assert restored.answer_in_chat is True

    def test_rows_saved_before_the_flag_existed_are_not_answerable_in_chat(
        self,
    ) -> None:
        restored = PendingFeedbackContext.from_dict(
            {
                "flow_id": "legacy-1",
                "flow_class": "test.Flow",
                "method_name": "review",
                "message": "Approve?",
            }
        )

        assert restored.answer_in_chat is False

    @pytest.mark.parametrize("answer_in_chat", [True, False])
    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_paused_flow_carries_the_steps_flag(
        self, mock_emit: MagicMock, answer_in_chat: bool
    ) -> None:
        class PausingProvider:
            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                raise HumanFeedbackPending(context=context)

        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = SQLiteFlowPersistence(os.path.join(tmpdir, "flows.db"))

            class ChatReviewFlow(Flow):
                @start()
                @human_feedback(
                    message="Approve?",
                    emit=["approved", "rejected"],
                    llm="gpt-4o-mini",
                    provider=PausingProvider(),
                    answer_in_chat=answer_in_chat,
                )
                def review(self):
                    return "draft"

            result = ChatReviewFlow(persistence=persistence).kickoff()

            assert isinstance(result, HumanFeedbackPending)
            assert result.context.answer_in_chat is answer_in_chat
            saved = persistence.load_pending_feedback(result.context.flow_id)
            assert saved is not None
            assert saved[1].answer_in_chat is answer_in_chat


# An exact emit option on resume


def _restore_paused_review(tmpdir: str, flow_id: str) -> tuple[Flow, list[str]]:
    """Restore a paused review whose step and context name no LLM at all."""
    routed: list[str] = []

    class ExactOptionFlow(Flow):
        @start()
        @human_feedback(message="Approve?", emit=["approved", "rejected"])
        def review(self):
            return "draft"

        @listen("approved")
        def on_approved(self):
            routed.append("approved")

        @listen("rejected")
        def on_rejected(self):
            routed.append("rejected")

    persistence = SQLiteFlowPersistence(os.path.join(tmpdir, "flows.db"))
    persistence.save_pending_feedback(
        flow_uuid=flow_id,
        context=PendingFeedbackContext(
            flow_id=flow_id,
            flow_class="test.ExactOptionFlow",
            method_name="review",
            method_output="draft",
            message="Approve?",
            emit=["approved", "rejected"],
        ),
        state_data={"id": flow_id},
    )
    return ExactOptionFlow.from_pending(flow_id, persistence), routed


@pytest.mark.usefixtures("no_llm_configured")
class TestExactOptionOnResume:
    """Resuming with an exact emit option routes without a classifying model."""

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_exact_option_routes_with_no_llm_configured(
        self, mock_emit: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            flow, routed = _restore_paused_review(tmpdir, "exact-resume-1")

            flow.resume("  rejected\n")

        assert routed == ["rejected"]
        assert flow.last_human_feedback.outcome == "rejected"
        assert flow.last_human_feedback.feedback == "  rejected\n"

    @pytest.mark.asyncio
    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    async def test_exact_option_routes_on_async_resume(
        self, mock_emit: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            flow, routed = _restore_paused_review(tmpdir, "exact-resume-async")

            await flow.resume_async("approved")

        assert routed == ["approved"]
        assert flow.last_human_feedback.outcome == "approved"

    @pytest.mark.parametrize("feedback", ["Approved", "approved, ship it"])
    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_anything_else_is_classified_by_the_model(
        self, mock_emit: MagicMock, feedback: str
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            flow, routed = _restore_paused_review(tmpdir, "classified-resume")

            with patch.object(flow, "_collapse_to_outcome", return_value="rejected"):
                flow.resume(feedback)

        assert routed == ["rejected"]

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_free_text_with_no_llm_configured_still_fails_to_classify(
        self, mock_emit: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            flow, routed = _restore_paused_review(tmpdir, "unclassified-resume")

            with pytest.raises(
                HumanFeedbackCollapseError, match="Could not classify human feedback"
            ):
                flow.resume("Approved")

        assert routed == []
