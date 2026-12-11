"""Tests for reading the provider catalog that backs ``crewai create``."""

from pathlib import Path

import pytest

from crewai_cli import provider as provider_module


def test_get_provider_data_skips_entries_with_a_null_litellm_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The LiteLLM feed can carry ``litellm_provider: null``.

    ``dict.get("litellm_provider", "")`` returns ``None`` when the key is
    present but null, so calling ``.strip()`` on it raised ``AttributeError``
    and aborted ``crewai create crew``. Such an entry must be skipped instead.
    """
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setattr(
        provider_module,
        "load_provider_data",
        lambda *_args, **_kwargs: {
            "openai/gpt-4o": {"litellm_provider": None, "mode": "chat"},
            "anthropic/claude-3": {"litellm_provider": "anthropic"},
            "not-a-mapping": "anthropic",
        },
    )

    data = provider_module.get_provider_data()

    assert data == {"anthropic": ["anthropic/claude-3"]}
