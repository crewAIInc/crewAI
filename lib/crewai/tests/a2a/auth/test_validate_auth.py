"""Tests for validate_auth_against_agent_card security semantics."""

from __future__ import annotations

from a2a.client.errors import A2AClientHTTPError
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    APIKeySecurityScheme,
    HTTPAuthSecurityScheme,
    SecurityScheme,
)
import pytest

from crewai.a2a.auth.client_schemes import APIKeyAuth, BearerTokenAuth
from crewai.a2a.auth.utils import validate_auth_against_agent_card


def _card(security: list[dict[str, list[str]]]) -> AgentCard:
    return AgentCard(
        name="test",
        description="test",
        url="https://example.com",
        version="1.0",
        capabilities=AgentCapabilities(),
        default_input_modes=["text"],
        default_output_modes=["text"],
        skills=[],
        security=security,
        security_schemes={
            "bearer": SecurityScheme(
                root=HTTPAuthSecurityScheme(scheme="bearer", type="http")
            ),
            "apikey": SecurityScheme(
                root=APIKeySecurityScheme(
                    name="X-API-Key", in_="header", type="apiKey"
                )
            ),
        },
    )


class TestValidateAuthAgainstAgentCard:
    def test_later_alternative_satisfies_card(self) -> None:
        """security entries are alternatives: matching any one is enough."""
        card = _card([{"bearer": []}, {"apikey": []}])

        validate_auth_against_agent_card(card, APIKeyAuth(api_key="key"))

    def test_first_alternative_still_satisfies_card(self) -> None:
        card = _card([{"bearer": []}, {"apikey": []}])

        validate_auth_against_agent_card(card, BearerTokenAuth(token="token"))

    def test_schemes_in_one_requirement_are_all_required(self) -> None:
        """Schemes inside one requirement object are conjunctive."""
        card = _card([{"bearer": [], "apikey": []}])

        with pytest.raises(A2AClientHTTPError):
            validate_auth_against_agent_card(
                card, BearerTokenAuth(token="token")
            )

    def test_empty_requirement_makes_auth_optional(self) -> None:
        validate_auth_against_agent_card(_card([{}]), None)
        validate_auth_against_agent_card(
            _card([{"bearer": []}, {}]), APIKeyAuth(api_key="key")
        )

    def test_no_auth_rejected_when_required(self) -> None:
        with pytest.raises(A2AClientHTTPError):
            validate_auth_against_agent_card(_card([{"bearer": []}]), None)

    def test_unknown_scheme_name_does_not_satisfy(self) -> None:
        card = _card([{"missing": []}, {"apikey": []}])

        validate_auth_against_agent_card(card, APIKeyAuth(api_key="key"))
        with pytest.raises(A2AClientHTTPError):
            validate_auth_against_agent_card(
                _card([{"missing": []}]), APIKeyAuth(api_key="key")
            )
