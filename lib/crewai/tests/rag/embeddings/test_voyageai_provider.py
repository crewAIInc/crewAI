import pytest
from crewai.rag.embeddings.providers.voyageai.voyageai_provider import (
    VoyageAIProvider,
)
from pydantic import ValidationError


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_retries": -1},
        {"timeout": 0},
        {"timeout": -5.0},
        {"output_dimension": 0},
        {"output_dimension": -256},
    ],
)
def test_voyageai_rejects_non_positive_limits(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        VoyageAIProvider(api_key="test-key", **kwargs)


def test_voyageai_accepts_valid_limits() -> None:
    provider = VoyageAIProvider(
        api_key="test-key", max_retries=0, timeout=30.0, output_dimension=1024
    )
    assert provider.max_retries == 0
    assert provider.timeout == 30.0
    assert provider.output_dimension == 1024
