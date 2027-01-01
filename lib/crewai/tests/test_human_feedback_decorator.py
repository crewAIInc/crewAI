"""Unit tests for the @human_feedback decorator.

This module tests the @human_feedback decorator's validation logic,
async support, and attribute preservation functionality.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    ValidationError,
)

from crewai.constants import DEFAULT_LLM_MODEL
from crewai.flow import Flow, human_feedback, listen, persist, start
from crewai.flow.human_feedback import human_feedback as compat_human_feedback
from crewai.flow.human_feedback import (
    HumanFeedbackCollapseError,
    HumanFeedbackConfig,
    HumanFeedbackResult,
    _resolve_llm_instance,
)


class TestHumanFeedbackValidation:
    """Tests for decorator parameter validation."""

    def test_emit_allows_omitted_llm(self):
        """emit without an explicit llm is allowed; the engine resolves one later."""

        @human_feedback(
            message="Review this:",
            emit=["approve", "reject"],
        )
        def test_method(self):
            return "output"

        config = test_method.__human_feedback_config__
        assert config.emit == ["approve", "reject"]
        assert config.llm is None

    def test_emit_allows_explicit_llm_none(self):
        """llm=None with emit is the same as omitting llm."""

        @human_feedback(
            message="Review this:",
            emit=["approve", "reject"],
            llm=None,
        )
        def test_method(self):
            return "output"

        assert test_method.__human_feedback_config__.llm is None

    def test_default_outcome_requires_emit(self):
        """Test that specifying default_outcome without emit raises ValueError."""
        with pytest.raises(ValueError) as exc_info:

            @human_feedback(
                message="Review this:",
                default_outcome="approve",
            )
            def test_method(self):
                return "output"

        assert "requires emit" in str(exc_info.value)

    def test_default_outcome_must_be_in_emit(self):
        """Test that default_outcome must be one of the emit values."""
        with pytest.raises(ValueError) as exc_info:

            @human_feedback(
                message="Review this:",
                emit=["approve", "reject"],
                llm="gpt-4o-mini",
                default_outcome="invalid_outcome",
            )
            def test_method(self):
                return "output"

        assert "must be one of" in str(exc_info.value)

    def test_valid_configuration_with_routing(self):
        """Test that valid configuration with routing doesn't raise."""

        @human_feedback(
            message="Review this:",
            emit=["approve", "reject"],
            llm="gpt-4o-mini",
            default_outcome="reject",
        )
        def test_method(self):
            return "output"

        assert hasattr(test_method, "__human_feedback_config__")
        assert test_method.__human_feedback_config__.emit == ["approve", "reject"]
        assert not hasattr(test_method, "__is_router__")
        assert not hasattr(test_method, "__router_emit__")

    def test_valid_configuration_without_routing(self):
        """Test that valid configuration without routing doesn't raise."""

        @human_feedback(message="Review this:")
        def test_method(self):
            return "output"

        assert hasattr(test_method, "__human_feedback_config__")
        assert not hasattr(test_method, "__is_router__")

    def test_persist_preserves_human_feedback_config(self):
        """Test @persist preserves the config stamped by @human_feedback."""
        llm = object()

        @persist()
        @human_feedback(
            message="Review this:",
            emit=["approve", "reject"],
            llm=llm,
        )
        def test_method(self):
            return "output"

        assert hasattr(test_method, "__human_feedback_config__")
        assert test_method.__human_feedback_config__.llm is llm


class TestHumanFeedbackConfig:
    """Tests for HumanFeedbackConfig dataclass."""

    def test_config_creation(self):
        """Test HumanFeedbackConfig can be created with all parameters."""
        config = HumanFeedbackConfig(
            message="Test message",
            emit=["a", "b"],
            llm="gpt-4",
            default_outcome="a",
            metadata={"key": "value"},
        )

        assert config.message == "Test message"
        assert config.emit == ["a", "b"]
        assert config.llm == "gpt-4"
        assert config.default_outcome == "a"
        assert config.metadata == {"key": "value"}


def test_compat_import_path_records_answer_in_chat():
    class ChatReviewFlow(Flow):
        @start()
        @compat_human_feedback(
            message="Approve?", emit=["approved"], answer_in_chat=True
        )
        def review(self):
            return "draft"

    feedback = ChatReviewFlow.flow_definition().methods["review"].human_feedback
    assert feedback.answer_in_chat is True


class TestResolveLlmInstance:
    """Omitted decorator llm follows create_llm (project MODEL, then default)."""

    def test_none_uses_model_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("MODEL", "anthropic/claude-sonnet-4-5")
        monkeypatch.delenv("MODEL_NAME", raising=False)
        monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

        llm = _resolve_llm_instance(None)

        assert llm is not None
        assert "claude-sonnet-4-5" in getattr(llm, "model", "")

    def test_explicit_string_wins_over_model_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("MODEL", "anthropic/claude-sonnet-4-5")

        llm = _resolve_llm_instance("gpt-4o-mini")

        assert llm is not None
        assert getattr(llm, "model", "") == "gpt-4o-mini"

    def test_none_falls_back_to_default_model(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("MODEL", raising=False)
        monkeypatch.delenv("MODEL_NAME", raising=False)
        monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

        llm = _resolve_llm_instance(None)

        assert llm is not None
        assert getattr(llm, "model", "") == DEFAULT_LLM_MODEL


class TestHumanFeedbackResult:
    """Tests for HumanFeedbackResult dataclass."""

    def test_result_creation(self):
        """Test HumanFeedbackResult can be created with all fields."""
        result = HumanFeedbackResult(
            output={"title": "Test"},
            feedback="Looks good",
            outcome="approved",
            method_name="test_method",
        )

        assert result.output == {"title": "Test"}
        assert result.feedback == "Looks good"
        assert result.outcome == "approved"
        assert result.method_name == "test_method"
        assert isinstance(result.timestamp, datetime)
        assert result.metadata == {}

    def test_result_with_metadata(self):
        """Test HumanFeedbackResult with custom metadata."""
        result = HumanFeedbackResult(
            output="test",
            feedback="feedback",
            metadata={"channel": "slack", "user": "test_user"},
        )

        assert result.metadata == {"channel": "slack", "user": "test_user"}


class TestDecoratorAttributePreservation:
    """Tests for preserving Flow decorator attributes."""

    def test_preserves_start_method_attributes(self):
        """Test that @human_feedback preserves @start decorator attributes."""

        class TestFlow(Flow):
            @start()
            @human_feedback(message="Review:")
            def my_start_method(self):
                return "output"

        flow = TestFlow()
        method = flow._methods.get("my_start_method")
        assert method is not None
        fragment = getattr(method, "__flow_method_definition__", None)
        assert fragment is not None
        assert fragment.start is True

    def test_preserves_listen_method_definition(self):
        """Test that @human_feedback preserves the @listen method definition."""

        class TestFlow(Flow):
            @start()
            def begin(self):
                return "start"

            @listen("begin")
            @human_feedback(message="Review:")
            def review(self):
                return "review output"

        flow = TestFlow()
        method = flow._methods.get("review")
        assert method is not None
        fragment = getattr(method, "__flow_method_definition__", None)
        assert fragment is not None
        assert fragment.listen == "begin"

    def test_emit_is_stored_on_human_feedback_config(self):
        """Test that emit outcomes are stored on human feedback config."""

        @human_feedback(
            message="Review:",
            emit=["approved", "rejected"],
            llm="gpt-4o-mini",
        )
        def review_method(self):
            return "output"

        assert review_method.__human_feedback_config__.emit == [
            "approved",
            "rejected",
        ]
        assert not hasattr(review_method, "__is_router__")
        assert not hasattr(review_method, "__router_emit__")


class TestAsyncSupport:
    """Tests for async method support."""

    def test_async_method_detection(self):
        """Test that async methods are properly detected and wrapped."""

        @human_feedback(message="Review:")
        async def async_method(self):
            return "async output"

        assert asyncio.iscoroutinefunction(async_method)

    def test_sync_method_remains_sync(self):
        """Test that sync methods remain synchronous."""

        @human_feedback(message="Review:")
        def sync_method(self):
            return "sync output"

        assert not asyncio.iscoroutinefunction(sync_method)


class TestHumanFeedbackExecution:
    """Tests for actual human feedback execution."""

    @patch("builtins.input", return_value="This looks great!")
    @patch("builtins.print")
    def test_basic_feedback_collection(self, mock_print, mock_input):
        """Test basic feedback collection without routing."""

        class TestFlow(Flow):
            @start()
            @human_feedback(message="Please review:")
            def generate(self):
                return "Generated content"

        flow = TestFlow()

        with patch.object(flow, "_request_human_feedback", return_value="Great job!"):
            result = flow.kickoff()

        assert flow.last_human_feedback is not None
        assert flow.last_human_feedback.output == "Generated content"
        assert flow.last_human_feedback.feedback == "Great job!"

    @patch("builtins.input", return_value="")
    @patch("builtins.print")
    def test_empty_feedback_with_default_outcome(self, mock_print, mock_input):
        """Test empty feedback uses default_outcome for routing, but flow returns method output."""

        class TestFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                emit=["approved", "needs_work"],
                llm="gpt-4o-mini",
                default_outcome="needs_work",
            )
            def review(self):
                return "Content"

        flow = TestFlow()

        with patch.object(flow, "_request_human_feedback", return_value=""):
            result = flow.kickoff()

        # Flow result is the method's return value, NOT the collapsed outcome
        assert result == "Content"
        assert flow.last_human_feedback is not None
        # But the outcome is still correctly set for routing purposes
        assert flow.last_human_feedback.outcome == "needs_work"

    @patch("builtins.input", return_value="Approved!")
    @patch("builtins.print")
    def test_feedback_collapsing(self, mock_print, mock_input):
        """Test that feedback is collapsed to an outcome for routing, but flow returns method output."""

        class TestFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            def review(self):
                return "Content"

        flow = TestFlow()

        with (
            patch.object(flow, "_request_human_feedback", return_value="Looks great, approved!"),
            patch.object(flow, "_collapse_to_outcome", return_value="approved"),
        ):
            result = flow.kickoff()

        # Flow result is the method's return value, NOT the collapsed outcome
        assert result == "Content"
        assert flow.last_human_feedback is not None
        # But the outcome is still correctly set for routing purposes
        assert flow.last_human_feedback.outcome == "approved"

    @patch("builtins.input", return_value="Approved!")
    @patch("builtins.print")
    def test_omitted_llm_collapse_uses_project_model(
        self, mock_print, mock_input, monkeypatch: pytest.MonkeyPatch
    ):
        """When emit is set without llm=, collapse uses MODEL via create_llm."""
        monkeypatch.setenv("MODEL", "anthropic/claude-sonnet-4-5")
        monkeypatch.delenv("MODEL_NAME", raising=False)
        monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

        class TestFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                emit=["approved", "rejected"],
            )
            def review(self):
                return "Content"

        flow = TestFlow()

        with (
            patch.object(
                flow, "_request_human_feedback", return_value="Looks great, approved!"
            ),
            patch.object(flow, "_collapse_to_outcome", return_value="approved") as mock_collapse,
        ):
            result = flow.kickoff()

        assert result == "Content"
        mock_collapse.assert_called_once()
        collapse_llm = mock_collapse.call_args.kwargs["llm"]
        assert collapse_llm is not None
        assert "claude-sonnet-4-5" in getattr(collapse_llm, "model", "")


class TestHumanFeedbackHistory:
    """Tests for human feedback history tracking."""

    @patch("builtins.input", return_value="feedback")
    @patch("builtins.print")
    def test_history_accumulates(self, mock_print, mock_input):
        """Test that multiple feedbacks are stored in history."""

        class TestFlow(Flow):
            @start()
            @human_feedback(message="Review step 1:")
            def step1(self):
                return "Step 1 output"

            @listen(step1)
            @human_feedback(message="Review step 2:")
            def step2(self, prev):
                return "Step 2 output"

        flow = TestFlow()

        with patch.object(flow, "_request_human_feedback", return_value="feedback"):
            flow.kickoff()

        assert len(flow.human_feedback_history) == 2
        assert flow.human_feedback_history[0].method_name == "step1"
        assert flow.human_feedback_history[1].method_name == "step2"

    @patch("builtins.input", return_value="")
    @patch("builtins.print")
    def test_human_feedback_property_returns_last(self, mock_print, mock_input):
        """Test that human_feedback property returns the last result."""

        class TestFlow(Flow):
            @start()
            @human_feedback(message="Review:")
            def generate(self):
                return "output"

        flow = TestFlow()

        with patch.object(flow, "_request_human_feedback", return_value="last feedback"):
            flow.kickoff()

        assert flow.last_human_feedback is not None
        assert flow.last_human_feedback.feedback == "last feedback"
        assert flow.last_human_feedback is flow.last_human_feedback


class TestCollapseToOutcome:
    """Tests for the _collapse_to_outcome method."""

    def test_exact_match(self):
        """Test exact match returns the correct outcome."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.return_value = "approved"
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="I approve this",
                outcomes=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

        assert result == "approved"

    def test_partial_match(self):
        """Test partial match finds the outcome in the response."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.return_value = "The outcome is approved based on the feedback"
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="Looks good",
                outcomes=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

        assert result == "approved"

    def test_unmatched_response_raises(self):
        """Unmatched LLM text fails closed instead of taking emit[0]."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.return_value = "something completely different"
            MockLLM.return_value = mock_llm

            with pytest.raises(HumanFeedbackCollapseError, match="Could not match"):
                flow._collapse_to_outcome(
                    feedback="Unclear feedback",
                    outcomes=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )

    def test_both_llm_calls_fail_raises(self):
        """When both structured and simple prompting fail, raise instead of emit[0]."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.side_effect = RuntimeError("Model not found")
            MockLLM.return_value = mock_llm

            with pytest.raises(HumanFeedbackCollapseError, match="Could not classify"):
                flow._collapse_to_outcome(
                    feedback="looks great, approve it",
                    outcomes=["needs_changes", "approved"],
                    llm="gemini-3-flash-preview",
                )

    def test_structured_fails_but_simple_succeeds(self):
        """When structured output fails but simple prompting works, use that."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.side_effect = [
                RuntimeError("Function calling not supported"),
                "approved",
            ]
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="looks great",
                outcomes=["needs_changes", "approved"],
                llm="gpt-4o-mini",
            )

        assert result == "approved"

    def test_collapse_failure_does_not_route_to_first_emit(self):
        """A failed collapse must not fire the first emit listener."""
        routed: list[str] = []

        class TestFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            def review(self):
                return "payment of $10"

            @listen("approved")
            def send_money(self):
                routed.append("approved")
                return "sent"

            @listen("rejected")
            def stop(self):
                routed.append("rejected")
                return "stopped"

        flow = TestFlow()
        with (
            patch.object(
                flow, "_request_human_feedback", return_value="no, reject this"
            ),
            patch.object(
                flow,
                "_collapse_to_outcome",
                side_effect=HumanFeedbackCollapseError("failed"),
            ),
        ):
            with pytest.raises(HumanFeedbackCollapseError, match="failed"):
                flow.kickoff()

        assert routed == []

    def test_unresolved_collapse_llm_raises(self):
        """If no LLM can be resolved, do not take emit[0]."""

        class TestFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                emit=["approved", "rejected"],
            )
            def review(self):
                return "payment of $10"

        flow = TestFlow()
        with (
            patch.object(
                flow, "_request_human_feedback", return_value="no, reject this"
            ),
            patch(
                "crewai.flow.runtime._resolve_llm_instance",
                return_value=None,
            ),
        ):
            with pytest.raises(HumanFeedbackCollapseError, match="Could not resolve"):
                flow.kickoff()


class TestHumanFeedbackLearn:
    """Tests for the learn=True HITL learning feature."""

    def test_learn_false_does_not_interact_with_memory(self):
        """When learn=False (default), memory is never touched."""

        class LearnOffFlow(Flow):
            @start()
            @human_feedback(message="Review:", learn=False)
            def produce(self):
                return "output"

        flow = LearnOffFlow()
        flow.memory = MagicMock()

        with patch.object(
            flow, "_request_human_feedback", return_value="looks good"
        ):
            flow.kickoff()

        # memory.recall and memory.remember_many should NOT be called
        flow.memory.recall.assert_not_called()
        flow.memory.remember_many.assert_not_called()

    def test_learn_true_stores_distilled_lessons(self):
        """When learn=True and feedback has substance, lessons are distilled and stored."""

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def produce(self):
                return "draft article"

        flow = LearnFlow()
        flow.memory = MagicMock()
        flow.memory.recall.return_value = []

        with (
            patch.object(
                flow, "_request_human_feedback", return_value="Always add citations"
            ),
            patch("crewai.llm.LLM") as MockLLM,
        ):
            from crewai.flow.human_feedback import DistilledLessons

            mock_llm = MagicMock()
            mock_llm.supports_function_calling.return_value = True
            # Distillation call -> returns structured lessons
            mock_llm.call.return_value = DistilledLessons(
                lessons=["Always include source citations when making factual claims"]
            )
            MockLLM.return_value = mock_llm

            flow.kickoff()

        # remember_many should be called with the distilled lesson
        flow.memory.remember_many.assert_called_once()
        lessons = flow.memory.remember_many.call_args.args[0]
        assert len(lessons) == 1
        assert "citations" in lessons[0].lower()
        # source should be "hitl"
        assert flow.memory.remember_many.call_args.kwargs.get("source") == "hitl"

    def test_learn_true_pre_reviews_with_past_lessons(self):
        """When learn=True and past lessons exist, output is pre-reviewed before human sees it."""
        from crewai.memory.types import MemoryMatch, MemoryRecord

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def produce(self):
                return "draft without citations"

        flow = LearnFlow()
        flow.memory = MagicMock()
        flow.memory.recall.return_value = [
            MemoryMatch(
                record=MemoryRecord(
                    content="Always include source citations when making factual claims",
                    embedding=[],
                ),
                score=0.9,
                match_reasons=["semantic"],
            )
        ]

        captured_output = {}

        def capture_feedback(
            message, output, metadata=None, emit=None, method_name="", default_outcome=None
        ):
            captured_output["shown_to_human"] = output
            return "approved"

        with (
            patch.object(flow, "_request_human_feedback", side_effect=capture_feedback),
            patch("crewai.llm.LLM") as MockLLM,
        ):
            from crewai.flow.human_feedback import DistilledLessons, PreReviewResult

            mock_llm = MagicMock()
            mock_llm.supports_function_calling.return_value = True
            # Pre-review returns structured improved output, distillation returns empty lessons
            mock_llm.call.side_effect = [
                PreReviewResult(improved_output="draft with citations added"),
                DistilledLessons(lessons=[]),  # "approved" has no new lessons
            ]
            MockLLM.return_value = mock_llm

            flow.kickoff()

        assert captured_output["shown_to_human"] == "draft with citations added"
        # recall was called to find past lessons
        flow.memory.recall.assert_called_once()

    def test_learn_true_empty_feedback_does_not_store(self):
        """When learn=True but feedback is empty, no lessons are stored."""

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def produce(self):
                return "output"

        flow = LearnFlow()
        flow.memory = MagicMock()
        flow.memory.recall.return_value = []

        with patch.object(
            flow, "_request_human_feedback", return_value=""
        ):
            flow.kickoff()

        flow.memory.remember_many.assert_not_called()

    def test_learn_true_omits_llm_by_default(self):
        """When learn=True and llm is not set, config.llm stays None for runtime resolve."""

        @human_feedback(message="Review:", learn=True)
        def test_method(self):
            return "output"

        config = test_method.__human_feedback_config__
        assert config is not None
        assert config.learn is True
        assert config.llm is None

    def test_pre_review_failure_logs_and_returns_raw_output(self, caplog):
        """Pre-review LLM failure falls back to raw output AND logs a warning."""
        from crewai.memory.types import MemoryMatch, MemoryRecord

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def produce(self):
                return "raw draft"

        flow = LearnFlow()
        flow.memory = MagicMock()
        flow.memory.recall.return_value = [
            MemoryMatch(
                record=MemoryRecord(content="some lesson", embedding=[]),
                score=0.9,
                match_reasons=["semantic"],
            )
        ]

        captured: dict[str, Any] = {}

        def capture_feedback(
            message, output, metadata=None, emit=None, method_name="", default_outcome=None
        ):
            captured["shown_to_human"] = output
            return ""

        with (
            patch.object(flow, "_request_human_feedback", side_effect=capture_feedback),
            patch("crewai.llm.LLM") as MockLLM,
            caplog.at_level("WARNING", logger="crewai.flow.human_feedback"),
        ):
            mock_llm = MagicMock()
            mock_llm.supports_function_calling.return_value = True
            mock_llm.call.side_effect = RuntimeError("simulated pre-review failure")
            MockLLM.return_value = mock_llm

            flow.kickoff()

        assert captured["shown_to_human"] == "raw draft"
        assert any(
            "HITL pre-review failed" in rec.message
            and rec.levelname == "WARNING"
            and rec.exc_info is not None
            for rec in caplog.records
        )

    def test_pre_review_failure_strict_reraises(self):
        """When learn_strict=True, pre-review failures propagate instead of falling back."""
        from crewai.memory.types import MemoryMatch, MemoryRecord

        class LearnFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                llm="gpt-4o-mini",
                learn=True,
                learn_strict=True,
            )
            def produce(self):
                return "raw draft"

        flow = LearnFlow()
        flow.memory = MagicMock()
        flow.memory.recall.return_value = [
            MemoryMatch(
                record=MemoryRecord(content="some lesson", embedding=[]),
                score=0.9,
                match_reasons=["semantic"],
            )
        ]

        with (
            patch.object(flow, "_request_human_feedback", return_value=""),
            patch("crewai.llm.LLM") as MockLLM,
        ):
            mock_llm = MagicMock()
            mock_llm.supports_function_calling.return_value = True
            mock_llm.call.side_effect = RuntimeError("simulated pre-review failure")
            MockLLM.return_value = mock_llm

            with pytest.raises(RuntimeError, match="simulated pre-review failure"):
                flow.kickoff()

    def test_distillation_failure_logs_and_does_not_block_flow(self, caplog):
        """Distillation LLM failure logs a warning but does not break the flow."""

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def produce(self):
                return "raw draft"

        flow = LearnFlow()
        flow.memory = MagicMock()
        flow.memory.recall.return_value = []

        with (
            patch.object(
                flow, "_request_human_feedback", return_value="please add citations"
            ),
            patch("crewai.llm.LLM") as MockLLM,
            caplog.at_level("WARNING", logger="crewai.flow.human_feedback"),
        ):
            mock_llm = MagicMock()
            mock_llm.supports_function_calling.return_value = True
            mock_llm.call.side_effect = RuntimeError("simulated distill failure")
            MockLLM.return_value = mock_llm

            flow.kickoff()  # must not raise

        flow.memory.remember_many.assert_not_called()
        assert any(
            "HITL lesson distillation failed" in rec.message
            and rec.levelname == "WARNING"
            for rec in caplog.records
        )

    def test_learn_strict_config_propagates(self):
        """learn_strict is captured on the decorator config."""

        @human_feedback(message="Review:", learn=True, learn_strict=True)
        def test_method(self):
            return "output"

        config = test_method.__human_feedback_config__
        assert config is not None
        assert config.learn_strict is True


class _Draft(BaseModel):
    title: str
    body: str


def _lesson(content: str) -> Any:
    from crewai.memory.types import MemoryMatch, MemoryRecord

    return MemoryMatch(
        record=MemoryRecord(content=content, embedding=[]),
        score=0.9,
        match_reasons=["semantic"],
    )


def _review_llm(*responses: Any, function_calling: bool = True) -> MagicMock:
    llm = MagicMock()
    llm.supports_function_calling.return_value = function_calling
    llm.call.side_effect = list(responses)
    return llm


def _run_learning_flow(
    output: Any, llm: MagicMock, feedback: str = "", *, learn_strict: bool = False
) -> tuple[Flow, dict[str, Any]]:
    """Kick off a one-step learn=True flow whose method returns ``output``."""

    class LearningFlow(Flow):
        @start()
        @human_feedback(
            message="Review:", llm="gpt-4o-mini", learn=True, learn_strict=learn_strict
        )
        def draft(self):
            return output

    flow = LearningFlow()
    flow.memory = MagicMock()
    flow.memory.recall.return_value = [_lesson("Titles use sentence case")]
    seen: dict[str, Any] = {}

    def show(
        message, output, metadata=None, emit=None, method_name="", default_outcome=None
    ):
        seen["shown"] = output
        return feedback

    with (
        patch.object(flow, "_request_human_feedback", side_effect=show),
        patch("crewai.llm.LLM", return_value=llm),
    ):
        flow.kickoff()
    return flow, seen


class TestPreReviewKeepsOutputType:
    """learn=True pre-review must not change the type of what the human approves."""

    def test_pydantic_output_is_rewritten_into_the_same_model(self):
        llm = _review_llm(_Draft(title="Launch day", body="We shipped."))

        flow, seen = _run_learning_flow(_Draft(title="Launch Day", body="We shipped."), llm)

        assert seen["shown"] == _Draft(title="Launch day", body="We shipped.")
        assert flow.last_human_feedback.output == seen["shown"]
        assert llm.call.call_args.kwargs["response_model"] is _Draft
        assert '"title":"Launch Day"' in llm.call.call_args.args[0][1]["content"]

    def test_pydantic_output_parses_a_json_string_response(self):
        # LiteLLM-routed models return structured output as a JSON string.
        llm = _review_llm('{"title": "Launch day", "body": "We shipped."}')

        _, seen = _run_learning_flow(_Draft(title="Launch Day", body="We shipped."), llm)

        assert seen["shown"] == _Draft(title="Launch day", body="We shipped.")

    def test_dict_output_reaches_the_reviewer_unchanged(self):
        output = {"title": "Launch Day", "body": "We shipped."}
        llm = _review_llm()

        flow, seen = _run_learning_flow(output, llm)

        assert seen["shown"] is output
        assert flow.last_human_feedback.output is output
        flow.memory.recall.assert_not_called()
        llm.call.assert_not_called()

    def test_text_output_parses_a_json_string_response(self):
        llm = _review_llm('{"improved_output": "Launch day"}')

        _, seen = _run_learning_flow("Launch Day", llm)

        assert seen["shown"] == "Launch day"

    def test_invalid_structured_result_falls_back_to_the_original(self):
        original = _Draft(title="Launch Day", body="We shipped.")
        llm = _review_llm('{"title": "Launch day"}')

        _, seen = _run_learning_flow(original, llm)

        assert seen["shown"] is original

    def test_invalid_structured_result_raises_when_strict(self):
        llm = _review_llm('{"title": "Launch day"}')

        with pytest.raises(ValidationError, match="body"):
            _run_learning_flow(
                _Draft(title="Launch Day", body="We shipped."), llm, learn_strict=True
            )


class _Handle:
    """An object pydantic cannot serialize to JSON."""


class _WithHandle(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    title: str
    handle: _Handle


class _Account(BaseModel):
    name: str
    token: SecretStr


class _Tagged(BaseModel):
    title: str
    row_id: str = Field(default="", exclude=True)


class _Report(BaseModel):
    title: str
    owner: _Account | None = None
    accounts: list[_Account] = []
    by_name: dict[str, _Account] = {}
    tagged: list[_Tagged] = []


class _Aliased(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True, validate_by_name=True)

    title: str = Field(alias="headline")
    body: str


_ACCOUNT = _Account(name="ana", token=SecretStr("tok-123"))


class _Session(BaseModel):
    title: str
    _token: str = PrivateAttr(default="")


class _Workspace(BaseModel):
    title: str
    owner: _Session | None = None
    sessions: list[_Session] = []
    by_name: dict[str, _Session] = {}


def _session(token: str = "tok-live") -> _Session:
    session = _Session(title="Launch Day")
    session._token = token
    return session


class TestPreReviewKeepsWhatItCannotSee:
    def test_unserializable_output_falls_back_to_the_original(self):
        original = _WithHandle(title="Launch Day", handle=_Handle())
        llm = _review_llm()

        _, seen = _run_learning_flow(original, llm)

        assert seen["shown"] is original
        llm.call.assert_not_called()

    def test_unserializable_output_raises_when_strict(self):
        from pydantic_core import PydanticSerializationError

        with pytest.raises(PydanticSerializationError, match="Unable to serialize"):
            _run_learning_flow(
                _WithHandle(title="Launch Day", handle=_Handle()),
                _review_llm(),
                learn_strict=True,
            )

    @pytest.mark.parametrize(
        "original",
        [
            _Account(name="ana", token=SecretStr("tok-123")),
            _Tagged(title="Launch Day", row_id="r1"),
            _Report(title="Q3", owner=_ACCOUNT),
            _Report(title="Q3", accounts=[_ACCOUNT]),
            _Report(title="Q3", by_name={"ana": _ACCOUNT}),
            _Report(title="Q3", tagged=[_Tagged(title="t", row_id="r1")]),
            _session(),
            _Workspace(title="Q3", owner=_session()),
            _Workspace(title="Q3", sessions=[_session()]),
            _Workspace(title="Q3", by_name={"ana": _session()}),
        ],
        ids=[
            "secret",
            "excluded",
            "nested",
            "list",
            "dict",
            "list-excluded",
            "private",
            "nested-private",
            "list-private",
            "dict-private",
        ],
    )
    def test_model_with_hidden_values_reaches_the_reviewer_unchanged(self, original):
        # The LLM would see secrets masked and excluded fields not at all, so a
        # model rebuilt from its review would lose them.
        llm = _review_llm()

        flow, seen = _run_learning_flow(original, llm)

        assert seen["shown"] is original
        assert flow.last_human_feedback.output is original
        flow.memory.recall.assert_not_called()
        llm.call.assert_not_called()

    def test_model_without_hidden_values_is_still_reviewed(self):
        llm = _review_llm('{"title": "Q3 report", "owner": null}')

        _, seen = _run_learning_flow(_Report(title="Q3"), llm)

        assert seen["shown"] == _Report(title="Q3 report")

    def test_private_attribute_left_at_its_default_is_still_reviewed(self):
        # A rebuilt model resets private attributes to their defaults, which only
        # loses data when the value had changed.
        llm = _review_llm('{"title": "Launch day"}')

        _, seen = _run_learning_flow(_Session(title="Launch Day"), llm)

        assert seen["shown"] == _Session(title="Launch day")
        llm.call.assert_called_once()

    def test_edits_to_aliased_fields_are_kept(self):
        llm = _review_llm('{"headline": "Launch day", "body": "We shipped."}')

        _, seen = _run_learning_flow(
            _Aliased(title="Launch Day", body="We shipped."), llm
        )

        assert seen["shown"].title == "Launch day"
        assert '"headline":"Launch Day"' in llm.call.call_args.args[0][1]["content"]


class TestDistillationParsesJsonStrings:
    def test_lessons_returned_as_a_json_string_are_stored(self):
        from crewai.flow.human_feedback import PreReviewResult

        llm = _review_llm(
            PreReviewResult(improved_output="Launch day"),
            '{"lessons": ["Titles use sentence case"]}',
        )

        flow, _ = _run_learning_flow("Launch Day", llm, feedback="Sentence case, please")

        flow.memory.remember_many.assert_called_once_with(
            ["Titles use sentence case"], source="hitl"
        )


class TestHumanFeedbackFinalOutputPreservation:
    """Tests for preserving method return value as flow's final output when @human_feedback with emit is terminal.

    This addresses the bug where the flow's final output was the collapsed outcome string (e.g., 'approved')
    instead of the method's actual return value when a @human_feedback method with emit is the final method.
    """

    @patch("builtins.input", return_value="Looks good!")
    @patch("builtins.print")
    def test_final_output_is_method_return_not_collapsed_outcome(
        self, mock_print, mock_input
    ):
        """When @human_feedback with emit is the final method, flow output is the method's return value."""

        class FinalHumanFeedbackFlow(Flow):
            @start()
            @human_feedback(
                message="Review this content:",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            def generate_and_review(self):
                return {"title": "My Article", "content": "Article content here", "status": "ready"}

        flow = FinalHumanFeedbackFlow()

        with (
            patch.object(flow, "_request_human_feedback", return_value="Looks great, approved!"),
            patch.object(flow, "_collapse_to_outcome", return_value="approved"),
        ):
            result = flow.kickoff()

        # The final output should be the actual method return value, not the collapsed outcome
        assert isinstance(result, dict), f"Expected dict, got {type(result).__name__}: {result}"
        assert result == {"title": "My Article", "content": "Article content here", "status": "ready"}
        # But the outcome should still be tracked in last_human_feedback
        assert flow.last_human_feedback is not None
        assert flow.last_human_feedback.outcome == "approved"

    @patch("builtins.input", return_value="approved")
    @patch("builtins.print")
    def test_routing_still_works_with_downstream_listener(self, mock_print, mock_input):
        """When @human_feedback has a downstream listener, routing still triggers the listener."""
        publish_called = []

        class RoutingFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            def review(self):
                return {"content": "original content"}

            @listen("approved")
            def publish(self):
                publish_called.append(True)
                return {"published": True, "timestamp": "2024-01-01"}

        flow = RoutingFlow()

        with (
            patch.object(flow, "_request_human_feedback", return_value="LGTM"),
            patch.object(flow, "_collapse_to_outcome", return_value="approved"),
        ):
            result = flow.kickoff()

        assert len(publish_called) == 1, "publish() should have been called"
        assert result == {"published": True, "timestamp": "2024-01-01"}

    @patch("builtins.input", return_value="")
    @patch("builtins.print")
    @pytest.mark.asyncio
    async def test_async_human_feedback_final_output_preserved(self, mock_print, mock_input):
        """Async @human_feedback methods also preserve the real return value."""

        class AsyncFinalFlow(Flow):
            @start()
            @human_feedback(
                message="Review async content:",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
                default_outcome="approved",
            )
            async def async_generate(self):
                return {"async_data": "value", "computed": 42}

        flow = AsyncFinalFlow()

        with (
            patch.object(flow, "_request_human_feedback", return_value=""),
        ):
            result = await flow.kickoff_async()

        assert isinstance(result, dict), f"Expected dict, got {type(result).__name__}: {result}"
        assert result == {"async_data": "value", "computed": 42}
        assert flow.last_human_feedback.outcome == "approved"

    @patch("builtins.input", return_value="feedback")
    @patch("builtins.print")
    def test_method_outputs_contains_real_output(self, mock_print, mock_input):
        """The _method_outputs list should contain the real method output, not the collapsed outcome."""

        class OutputTrackingFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            def generate(self):
                return {"data": "real output"}

        flow = OutputTrackingFlow()

        with (
            patch.object(flow, "_request_human_feedback", return_value="approved"),
            patch.object(flow, "_collapse_to_outcome", return_value="approved"),
        ):
            flow.kickoff()

        # method_outputs should contain the real output
        assert flow.method_outputs == [{"data": "real output"}]
        assert flow._method_outputs[0]["method"] == "generate"

    @patch("builtins.input", return_value="looks good")
    @patch("builtins.print")
    def test_none_return_value_is_preserved(self, mock_print, mock_input):
        """A method returning None should preserve None as flow output, not the outcome string."""

        class NoneReturnFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            def process(self):
                # Method does work but returns None (implicit)
                pass

        flow = NoneReturnFlow()

        with (
            patch.object(flow, "_request_human_feedback", return_value="ship it"),
            patch.object(flow, "_collapse_to_outcome", return_value="approved"),
        ):
            result = flow.kickoff()

        # Final output should be None (the method's real return), not "approved"
        assert result is None, f"Expected None, got {result!r}"
        assert flow.last_human_feedback.outcome == "approved"


def _exact_option_flow() -> tuple[Flow, list[str]]:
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

    return ExactOptionFlow(), routed


@pytest.mark.usefixtures("no_llm_configured")
class TestExactOptionInline:
    """An answer collected during the run that exactly names an emit option."""

    def test_exact_option_routes_with_no_llm_configured(self):
        flow, routed = _exact_option_flow()

        with patch.object(flow, "_request_human_feedback", return_value=" rejected "):
            flow.kickoff()

        assert routed == ["rejected"]
        assert flow.last_human_feedback.outcome == "rejected"
        assert flow.last_human_feedback.feedback == " rejected "

    def test_exact_option_from_a_provider_routes_with_no_llm_configured(self):
        class ButtonProvider:
            def request_feedback(self, context, flow):
                return "approved\n"

        routed: list[str] = []

        class ProviderFlow(Flow):
            @start()
            @human_feedback(
                message="Approve?",
                emit=["approved", "rejected"],
                provider=ButtonProvider(),
            )
            def review(self):
                return "draft"

            @listen("approved")
            def on_approved(self):
                routed.append("approved")

        ProviderFlow().kickoff()

        assert routed == ["approved"]

    @pytest.mark.parametrize("feedback", ["Approved", "approved, ship it"])
    def test_anything_else_is_classified_by_the_model(self, feedback: str):
        flow, routed = _exact_option_flow()

        with (
            patch.object(flow, "_request_human_feedback", return_value=feedback),
            patch.object(flow, "_collapse_to_outcome", return_value="rejected"),
        ):
            flow.kickoff()

        assert routed == ["rejected"]

    def test_exact_option_does_not_build_the_steps_llm(self):
        routed: list[str] = []

        class UnbuildableLlmFlow(Flow):
            @start()
            @human_feedback(
                message="Approve?",
                emit=["approved", "rejected"],
                llm="anthropic/claude-sonnet-4-5",
            )
            def review(self):
                return "draft"

            @listen("approved")
            def on_approved(self):
                routed.append("approved")

        flow = UnbuildableLlmFlow()
        with (
            patch.object(flow, "_request_human_feedback", return_value="approved"),
            patch(
                "crewai.flow.runtime._resolve_llm_instance",
                side_effect=ImportError("Anthropic native provider not available"),
            ),
        ):
            flow.kickoff()

        assert routed == ["approved"]

    def test_free_text_with_no_llm_configured_still_fails_to_classify(self):
        flow, routed = _exact_option_flow()

        with patch.object(flow, "_request_human_feedback", return_value="Approved"):
            with pytest.raises(
                HumanFeedbackCollapseError, match="Could not classify human feedback"
            ):
                flow.kickoff()

        assert routed == []

    @pytest.mark.parametrize(
        "emit", [["approved", "rejected"], ["rejected", "approved"]]
    )
    def test_empty_answer_never_takes_an_emit_option(self, emit: list[str]):
        routed: list[str] = []

        class NoDefaultFlow(Flow):
            @start()
            @human_feedback(message="Approve?", emit=emit)
            def review(self):
                return "draft"

            @listen("approved")
            def on_approved(self):
                routed.append("approved")

            @listen("rejected")
            def on_rejected(self):
                routed.append("rejected")

        flow = NoDefaultFlow()

        with patch.object(flow, "_request_human_feedback", return_value="  \n"):
            with pytest.raises(
                HumanFeedbackCollapseError, match="default_outcome"
            ):
                flow.kickoff()

        assert routed == []

    def test_empty_answer_from_a_provider_never_takes_an_emit_option(self):
        class SilentProvider:
            def request_feedback(self, context, flow):
                return ""

        routed: list[str] = []

        class ProviderFlow(Flow):
            @start()
            @human_feedback(
                message="Approve?",
                emit=["approved", "rejected"],
                provider=SilentProvider(),
            )
            def review(self):
                return "draft"

            @listen("approved")
            def on_approved(self):
                routed.append("approved")

        with pytest.raises(HumanFeedbackCollapseError, match="default_outcome"):
            ProviderFlow().kickoff()

        assert routed == []

    def test_empty_answer_routes_the_default_outcome_not_the_first_option(self):
        routed: list[str] = []

        class DefaultFlow(Flow):
            @start()
            @human_feedback(
                message="Approve?",
                emit=["approved", "rejected"],
                default_outcome="rejected",
            )
            def review(self):
                return "draft"

            @listen("approved")
            def on_approved(self):
                routed.append("approved")

            @listen("rejected")
            def on_rejected(self):
                routed.append("rejected")

        flow = DefaultFlow()

        with patch.object(flow, "_request_human_feedback", return_value=""):
            flow.kickoff()

        assert routed == ["rejected"]
        assert flow.last_human_feedback.outcome == "rejected"
