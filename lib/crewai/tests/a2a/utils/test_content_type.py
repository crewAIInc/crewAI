"""Tests for A2A content-type negotiation."""

from __future__ import annotations

from a2a.types import AgentCapabilities, AgentCard

from crewai.a2a.utils.content_type import negotiate_content_types, validate_content_type


def _card(
    input_modes: list[str], output_modes: list[str]
) -> AgentCard:
    return AgentCard(
        name="test-agent",
        description="Test agent",
        url="http://localhost:8000",
        version="1.0.0",
        capabilities=AgentCapabilities(),
        default_input_modes=input_modes,
        default_output_modes=output_modes,
        skills=[],
    )


def test_wildcard_client_mode_expands_to_every_matching_server_mode() -> None:
    card = _card(["text/plain"], ["image/png", "image/jpeg"])

    result = negotiate_content_types(
        card,
        client_input_modes=["text/plain"],
        client_output_modes=["image/*"],
        emit_event=False,
    )

    assert result.output_modes == ["image/png", "image/jpeg"]


def test_client_preference_order_is_preserved_when_wildcard_expands() -> None:
    card = _card(["text/plain"], ["image/jpeg", "application/json", "image/png"])

    result = negotiate_content_types(
        card,
        client_input_modes=["text/plain"],
        client_output_modes=["application/json", "image/*"],
        emit_event=False,
    )

    assert result.output_modes == ["application/json", "image/jpeg", "image/png"]


def test_parameterized_mime_type_matches_bare_type() -> None:
    card = _card(["text/plain"], ["text/plain; charset=utf-8"])

    result = negotiate_content_types(
        card,
        client_input_modes=["text/plain; charset=utf-8"],
        client_output_modes=["text/plain"],
        emit_event=False,
    )

    assert result.input_modes == ["text/plain"]
    assert result.output_modes == ["text/plain"]
    assert validate_content_type("text/plain; charset=utf-8", ["text/plain"])


def test_negotiated_modes_are_deduplicated_case_insensitively() -> None:
    card = _card(["text/plain"], ["text/plain"])

    result = negotiate_content_types(
        card,
        client_input_modes=["TEXT/PLAIN", "text/plain"],
        client_output_modes=["text/plain"],
        emit_event=False,
    )

    assert result.input_modes == ["text/plain"]


def test_concrete_client_mode_against_server_wildcard() -> None:
    card = _card(["image/*"], ["image/*"])

    result = negotiate_content_types(
        card,
        client_input_modes=["image/png"],
        client_output_modes=["image/*"],
        emit_event=False,
    )

    assert result.input_modes == ["image/png"]
    assert result.output_modes == ["image/*"]
