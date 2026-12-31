"""WatsonX provider numeric limits must be validated at construction."""

import pytest
from pydantic import ValidationError

from crewai.rag.embeddings.providers.ibm.watsonx import WatsonXProvider


def _provider(**kwargs: object) -> WatsonXProvider:
    return WatsonXProvider(
        model_id="ibm/slate-125m-english-rtrvr",
        url="https://us-south.ml.cloud.ibm.com",
        api_key="test-key",
        project_id="test-project",
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0},
        {"batch_size": -5},
        {"concurrency_limit": 0},
        {"concurrency_limit": -1},
        {"max_retries": -1},
        {"delay_time": -0.5},
    ],
)
def test_watsonx_rejects_non_positive_limits(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _provider(**kwargs)


def test_watsonx_accepts_boundary_values() -> None:
    provider = _provider(
        batch_size=1, concurrency_limit=1, max_retries=0, delay_time=0
    )
    assert provider.batch_size == 1
    assert provider.concurrency_limit == 1
    assert provider.max_retries == 0
    assert provider.delay_time == 0


def test_watsonx_defaults_unchanged() -> None:
    provider = _provider()
    assert provider.batch_size == 100
    assert provider.concurrency_limit == 10
    assert provider.max_retries is None
    assert provider.delay_time is None
