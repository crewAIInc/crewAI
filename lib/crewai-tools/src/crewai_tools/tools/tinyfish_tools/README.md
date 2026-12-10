# TinyFish Tools

Tools for working with the web through [TinyFish](https://www.tinyfish.ai):

- `TinyFishSearchTool`: search the web, news or research papers and get ranked results (title, url, snippet). Filters for recency, date window, country, language and domain.
- `TinyFishFetchTool`: read up to 10 URLs in one call, including pages that need JavaScript, as markdown, HTML or JSON.
- `TinyFishAgentTool`: give a goal and a URL; a web agent runs a real browser to click, fill forms and work through multi-step flows, then returns a structured result.
- `TinyFishBrowserTool`: open a page in a TinyFish remote browser and return the rendered text or HTML. Needs `playwright`.

## Installation

```shell
pip install 'crewai[tools]'
export TINYFISH_API_KEY='your_tinyfish_api_key'
```

Create a key at https://agent.tinyfish.ai/api-keys. Every tool also accepts `api_key=`.

## Example

```python
from crewai import Agent
from crewai_tools import TinyFishAgentTool, TinyFishFetchTool, TinyFishSearchTool

researcher = Agent(
    role="Research Analyst",
    goal="Answer questions with current, sourced information from the web",
    backstory="You search first, then read the most relevant pages.",
    tools=[TinyFishSearchTool(), TinyFishFetchTool(), TinyFishAgentTool()],
)
```

See the [TinyFish Tools docs page](https://docs.crewai.com/en/tools/search-research/tinyfishtools) for every argument.
