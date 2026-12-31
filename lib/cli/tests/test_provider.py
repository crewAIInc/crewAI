"""Tests for the provider catalog and cache used by model selection."""

from __future__ import annotations

from pathlib import Path

import crewai_cli.provider as provider
import pytest


def test_read_cache_file_returns_none_for_a_non_utf8_cache(tmp_path):
    cache = tmp_path / "provider_cache.json"
    cache.write_bytes(b'{"openai": ["caf\xe9-model"]}')

    assert provider.read_cache_file(cache) is None


def test_load_provider_data_refetches_a_non_utf8_cache(tmp_path, monkeypatch):
    cache = tmp_path / "provider_cache.json"
    cache.write_bytes(b'{"openai": ["caf\xe9-model"]}')
    fetched = {"openai": ["gpt-4o"]}
    monkeypatch.setattr(provider, "fetch_provider_data", lambda _: fetched)

    assert provider.load_provider_data(cache, cache_expiry=3600) == fetched


def test_get_provider_data_skips_entries_with_a_null_litellm_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setattr(
        provider,
        "load_provider_data",
        lambda *_args, **_kwargs: {
            "openai/gpt-4o": {"litellm_provider": None, "mode": "chat"},
            "anthropic/claude-3": {"litellm_provider": "anthropic"},
            "not-a-mapping": "anthropic",
        },
    )

    assert provider.get_provider_data() == {"anthropic": ["anthropic/claude-3"]}
