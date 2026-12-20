"""Tests for A2A client config limit validation."""

import pytest
from pydantic import ValidationError

from crewai.a2a.config import A2AClientConfig, A2AConfig


@pytest.mark.parametrize("config_cls", [A2AClientConfig, A2AConfig])
@pytest.mark.parametrize("field", ["timeout", "max_turns"])
@pytest.mark.parametrize("value", [0, -1])
def test_non_positive_limits_are_rejected(
    config_cls: type, field: str, value: int
) -> None:
    with pytest.raises(ValidationError):
        config_cls(endpoint="https://example.com", **{field: value})


@pytest.mark.parametrize("config_cls", [A2AClientConfig, A2AConfig])
def test_positive_limits_are_accepted(config_cls: type) -> None:
    config = config_cls(endpoint="https://example.com", timeout=30, max_turns=3)
    assert config.timeout == 30
    assert config.max_turns == 3
