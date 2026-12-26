# SerpWizSearchTool Documentation

## Description
The SerpWizSearchTool searches Google through the [SerpWiz](https://serpwiz.com) API. It returns organic results (title, link, snippet, position, and date when available), plus the knowledge panel and related searches when present.

## Installation
```shell
pip install 'crewai[tools]'
```

## Usage
```python
from crewai_tools import SerpWizSearchTool

tool = SerpWizSearchTool(
    n_results=10,  # Optional: number of results (default: 10; >10 fetches more pages)
    country="us",  # Optional: country code, sent as `gl` (default: "")
    locale="en",  # Optional: interface language, sent as `hl` (default: "")
)

results = tool.run(search_query="your search query")
```

## Configuration
1. Create an API key at https://serpwiz.com/dashboard/keys ($0.1125 per 1,000 queries, 1,000 free queries every month).
2. Set the environment variable `SERPWIZ_API_KEY`.
3. Optional: set `SERPWIZ_BASE_URL` to send requests through a proxy.

## Response Format
- `searchParameters`: the query and location parameters
- `organic`: list of `{title, link, snippet, position, date?}`
- `knowledgePanel`: knowledge panel data, when Google shows one
- `relatedSearches`: list of related search strings

API reference: https://serpwiz.com/docs/google-search
