from pydantic import BaseModel, Field

from crewai.agents.cache.cache_handler import CacheHandler
from crewai.tools.structured_tool import CrewStructuredTool
from crewai.utilities.string_utils import sanitize_tool_name


class CacheTools(BaseModel):
    """Default tools to hit the cache."""

    name: str = "Hit Cache"
    cache_handler: CacheHandler = Field(
        description="Cache Handler for the crew",
        default_factory=CacheHandler,
    )

    def tool(self) -> CrewStructuredTool:
        return CrewStructuredTool.from_function(
            func=self.hit_cache,
            name=sanitize_tool_name(self.name),
            description="Reads directly from the cache",
        )

    def hit_cache(self, key: str) -> str | None:
        # The key is agent-supplied: anything that is not
        # "tool:<name>|input:<input>" is a cache miss, not an error.
        # partition (not split) so an input containing "|input:" itself
        # is looked up whole instead of truncated at the delimiter.
        _, tool_marker, rest = key.partition("tool:")
        tool, input_marker, tool_input = rest.partition("|input:")
        if not tool_marker or not input_marker or not tool.strip():
            return None
        return self.cache_handler.read(tool.strip(), tool_input.strip())
