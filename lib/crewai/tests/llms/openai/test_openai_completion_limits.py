import pytest
from crewai.llms.providers.openai.completion import OpenAICompletion
from pydantic import ValidationError


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": -1.0},
        {"max_retries": -1},
        {"max_tokens": 0},
        {"max_tokens": -5},
        {"max_completion_tokens": 0},
        {"max_completion_tokens": -3},
    ],
)
def test_openai_completion_rejects_non_positive_limits(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        OpenAICompletion(model="gpt-4o", api_key="test-key", **kwargs)


def test_openai_completion_accepts_valid_limits() -> None:
    llm = OpenAICompletion(
        model="gpt-4o",
        api_key="test-key",
        timeout=30.0,
        max_retries=0,
        max_tokens=100,
        max_completion_tokens=100,
    )
    assert llm.timeout == 30.0
    assert llm.max_retries == 0
    assert llm.max_tokens == 100
    assert llm.max_completion_tokens == 100
