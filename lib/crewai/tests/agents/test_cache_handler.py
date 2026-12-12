"""Tests for the tool-result cache handler."""

from crewai.agents.cache.cache_handler import CacheHandler


def test_cache_keys_do_not_collide_across_tool_input_boundary() -> None:
    """A hyphen in a tool name must not alias a different tool/input pair."""
    cache = CacheHandler()
    cache.add(tool="lookup-city", input="paris", output="first")
    cache.add(tool="lookup", input="city-paris", output="second")

    assert cache.read(tool="lookup-city", input="paris") == "first"
    assert cache.read(tool="lookup", input="city-paris") == "second"


def test_cache_miss_returns_none() -> None:
    cache = CacheHandler()
    cache.add(tool="lookup", input="paris", output="first")

    assert cache.read(tool="lookup", input="london") is None
