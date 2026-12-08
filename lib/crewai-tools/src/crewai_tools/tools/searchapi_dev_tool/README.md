# SearchApiDevTool Documentation

## Description
The SearchApiDevTool is a multi-engine search tool that interfaces with the `searchapi.io` API to perform real-time internet searches across 100+ engines. It supports general web, news, shopping, jobs, YouTube, Bing and Baidu search, and returns structured JSON in each engine's native shape.

## Features
- Multi-engine search: `google` (default), `google_news`, `google_shopping`, `google_jobs`, `youtube`, `bing`, `baidu`
- Engine picked per query by the agent: news, product/shopping, job listings and video results without extra tools
- Structured results preserved in engine-native JSON shape (organic_results, news_results, shopping_results, video_results, jobs_results)
- Server-side proxy rotation and CAPTCHA solving handled by SearchApi
- Configurable number of results (`n_results`), pagination (`page`) and geo/locale targeting (`country`, `location`, `locale`, `device`)
- Optional result saving to file

## Installation
```shell
pip install 'crewai[tools]'
```

## Usage
```python
from crewai_tools import SearchApiDevTool

# Initialize the tool
tool = SearchApiDevTool(
    engine="google",  # Optional: default engine (google, google_news, google_shopping, google_jobs, youtube, bing, baidu)
    n_results=10,  # Optional: number of results to return per result array (default: 10)
    country="us",  # Optional: country code for geo targeting (default: None)
    location="New York",  # Optional: canonical location (mutually exclusive with country on SearchApi)
    locale="en-US",  # Optional: locale / language (default: None)
    device="desktop",  # Optional: desktop, mobile or tablet (default: None)
    page=0,  # Optional: 0-indexed page for pagination (default: 0, first page)
    save_file=False,  # Optional: save results to file (default: False)
)

# Execute a search on the default engine
results = tool._run(search_query="your search query")

# Execute a search on a specific engine
news = tool._run(search_query="latest AI news", engine="google_news")
jobs = tool._run(search_query="data engineer jobs", engine="google_jobs")
videos = tool._run(search_query="piano tutorials", engine="youtube")
```

Inject into a CrewAI agent (recommended pattern):
```python
from crewai import Agent

researcher = Agent(
    role="Market researcher",
    goal="Find the latest product reviews",
    backstory="You gather structured, up-to-date search results.",
    tools=[SearchApiDevTool(engine="google_news", n_results=5)],
)
```

## Configuration
1. **API Key Setup**:
   - Sign up for an account at `searchapi.io`
   - Obtain your API key
   - Set the environment variable: `SEARCHAPI_API_KEY`
   - Alternatively, pass `api_key="your-key"` to the constructor to override the env var per tool instance.

## Security

- The API key is sent only in the `Authorization: Bearer` header and **never** in the URL query string (so it does not leak into access logs, proxies, or browser history).
- The key is read from the `SEARCHAPI_API_KEY` environment variable (or a per-instance `api_key` argument); it is never hardcoded or logged.
- Redirects are disabled by default so the `Authorization` header can never be forwarded to a different origin.
- All requests go to the fixed `https://www.searchapi.io/api/v1/search` endpoint with a 30s timeout.

## Response Format
The tool returns structured data including:
- `searchParameters`: the engine, query and parameters used
- Engine-native result arrays, e.g. `organic_results` (google/bing/baidu), `news_results` (google_news), `shopping_results` (google_shopping), `jobs_results` (google_jobs), `video_results` (youtube)
- Supporting blocks when present (knowledge_graph, answer_box, people_also_ask, related_searches, etc.)
- `usage`: SearchApi usage / quota metadata when returned

Each result array is trimmed to `n_results`; the full structured shape is preserved for the chosen engine.
