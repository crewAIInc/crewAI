"""Regression coverage for uncoercible provider token values."""

import pytest

from crewai.types.usage_metrics import UsageMetrics, _coerce_int, _first_int


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan"), None, "bad"])
def test_invalid_token_values(value):
    assert _coerce_int(value) == 0


def test_alias_fallback_after_overflow():
    assert _first_int(
        {"prompt_tokens": float("inf"), "input_tokens": 17},
        "prompt_tokens",
        "input_tokens",
    ) == 17
    metrics = UsageMetrics.from_provider_dict(
        {"prompt_tokens": float("inf"), "input_tokens": 17, "output_tokens": 4}
    )
    assert metrics is not None
    assert metrics.prompt_tokens == 17
    assert metrics.total_tokens == 21


def test_valid_token_value():
    assert _coerce_int("13") == 13
