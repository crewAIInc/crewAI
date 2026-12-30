"""Tests for the provider cache used by the model-selection commands."""

from __future__ import annotations

import crewai_cli.provider as provider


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
