import pytest
from pydantic import ValidationError

from crewai.llms.providers.anthropic.completion import (
    AnthropicCompletion,
    _default_max_tokens_for_model,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": -1.0},
        {"timeout": float("inf")},
        {"timeout": float("-inf")},
        {"timeout": float("nan")},
        {"max_retries": -1},
        {"max_tokens": 0},
        {"max_tokens": -5},
    ],
)
def test_anthropic_completion_rejects_non_positive_limits(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        AnthropicCompletion(model="claude-sonnet-4-5", api_key="test-key", **kwargs)


def test_anthropic_completion_accepts_valid_limits() -> None:
    llm = AnthropicCompletion(
        model="claude-sonnet-4-5",
        api_key="test-key",
        timeout=30.0,
        max_retries=0,
        max_tokens=1024,
    )
    assert llm.timeout == 30.0
    assert llm.max_retries == 0
    assert llm.max_tokens == 1024


def test_anthropic_completion_defaults_unchanged() -> None:
    llm = AnthropicCompletion(model="claude-sonnet-4-5", api_key="test-key")
    assert llm.timeout is None
    assert llm.max_retries == 2
    assert llm.max_tokens == _default_max_tokens_for_model("claude-sonnet-4-5")
