"""Tests for CacheTools.hit_cache key parsing."""

import pytest

from crewai.tools.cache_tools.cache_tools import CacheTools


@pytest.fixture
def cache_tools() -> CacheTools:
    tools = CacheTools()
    tools.cache_handler.add("my tool", "some input", "cached!")
    tools.cache_handler.add("my tool", "input with |input: trick", "tricky!")
    return tools


def test_hit_cache_round_trip(cache_tools: CacheTools) -> None:
    assert cache_tools.hit_cache("tool:my tool|input:some input") == "cached!"


def test_hit_cache_input_containing_delimiter(cache_tools: CacheTools) -> None:
    key = "tool:my tool|input:input with |input: trick"
    assert cache_tools.hit_cache(key) == "tricky!"


@pytest.mark.parametrize(
    "key",
    ["garbage", "tool:my tool", "|input:some input", "", "tool:|input:some input"],
)
def test_hit_cache_malformed_key_is_a_miss(
    cache_tools: CacheTools, key: str
) -> None:
    assert cache_tools.hit_cache(key) is None
