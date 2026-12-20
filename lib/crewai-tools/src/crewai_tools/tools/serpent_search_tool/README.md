# Serpent web search

Set `SERPENT_API_KEY` in your environment. Calls may incur API charges.

```python
from crewai_tools.tools.serpent_search_tool import SerpentSearchTool

search = SerpentSearchTool()
results = search.run(query="rail passes", country="de", limit=5)
```

Pass the tool in the agent's tools list. Results contain titles, URLs and snippets in rank order. The result limit can be 1 to 10. The tool returns an empty list when no results are available.
