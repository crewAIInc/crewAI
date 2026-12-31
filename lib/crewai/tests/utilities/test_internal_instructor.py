"""Tests for ``InternalInstructor`` provider extraction."""

from __future__ import annotations

from crewai.utilities.internal_instructor import InternalInstructor


def _instructor_with_llm(llm: object) -> InternalInstructor:
    """Build an ``InternalInstructor`` without running ``__init__``.

    ``__init__`` imports ``instructor`` and builds a client, which is not
    needed to exercise ``_extract_provider``.
    """
    instructor = InternalInstructor.__new__(InternalInstructor)
    instructor.llm = llm
    return instructor


def test_extract_provider_defaults_bare_model_string_to_openai() -> None:
    instructor = _instructor_with_llm("gpt-4o")
    assert instructor._extract_provider() == "openai"


def test_extract_provider_reads_qualified_model_string() -> None:
    instructor = _instructor_with_llm("anthropic/claude-3-5-sonnet")
    assert instructor._extract_provider() == "anthropic"


def test_extract_provider_defaults_bare_model_attribute_to_openai() -> None:
    class FakeLLM:
        model = "gpt-4o"

    instructor = _instructor_with_llm(FakeLLM())
    assert instructor._extract_provider() == "openai"


def test_extract_provider_reads_qualified_model_attribute() -> None:
    class FakeLLM:
        model = "anthropic/claude-3-5-sonnet"

    instructor = _instructor_with_llm(FakeLLM())
    assert instructor._extract_provider() == "anthropic"
