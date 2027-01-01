from crewai.agents.cache.cache_handler import CacheHandler


def test_distinct_tool_and_input_pairs_with_same_joined_key_do_not_collide() -> None:
    handler = CacheHandler()

    handler.add(tool="a-b", input="c", output="first")
    handler.add(tool="a", input="b-c", output="second")

    assert handler.read(tool="a-b", input="c") == "first"
    assert handler.read(tool="a", input="b-c") == "second"
