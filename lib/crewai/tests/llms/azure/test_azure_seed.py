"""Native Azure provider must forward the configured seed."""

from crewai.llms.providers.azure.completion import AzureCompletion


def test_prepare_completion_params_includes_seed():
    completion = AzureCompletion(model="gpt-4o", api_key="test-key", seed=42)

    params = completion._prepare_completion_params(
        messages=[{"role": "user", "content": "Hello"}]
    )

    assert params.get("seed") == 42


def test_prepare_completion_params_omits_unset_seed():
    completion = AzureCompletion(model="gpt-4o", api_key="test-key")

    params = completion._prepare_completion_params(
        messages=[{"role": "user", "content": "Hello"}]
    )

    assert "seed" not in params
