"""Usage metrics must read nested counts from pydantic detail wrappers."""

from litellm.types.utils import CompletionTokensDetailsWrapper, PromptTokensDetailsWrapper

from crewai.types.usage_metrics import UsageMetrics


def test_from_provider_dict_reads_litellm_pydantic_details():
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "prompt_tokens_details": PromptTokensDetailsWrapper(cached_tokens=4),
        "completion_tokens_details": CompletionTokensDetailsWrapper(reasoning_tokens=3),
    }

    metrics = UsageMetrics.from_provider_dict(usage)

    assert metrics is not None
    assert metrics.cached_prompt_tokens == 4
    assert metrics.reasoning_tokens == 3


def test_from_provider_dict_still_reads_flat_dict_details():
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 4},
        "completion_tokens_details": {"reasoning_tokens": 3},
    }

    metrics = UsageMetrics.from_provider_dict(usage)

    assert metrics is not None
    assert metrics.cached_prompt_tokens == 4
    assert metrics.reasoning_tokens == 3
