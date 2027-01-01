# Lusor Tools for CrewAI

CrewAI `BaseTool` wrappers for controlling real iPhone and Android apps and extracting mobile app data through the Lusor REST API (`https://api.lusor.ai/v1`).

## Included tools

| Tool | Endpoint | Description |
| --- | --- | --- |
| `LusorScrapeTool` | `POST /v1/scrape`, `GET /v1/scrape/{id}` | Open an `app://` address or web URL on a phone and extract Markdown, structured JSON, screenshots, or video data. |
| `LusorSearchTool` | `POST /v1/search`, `GET /v1/search/{id}` | Search TikTok, Instagram, or YouTube videos on a phone and extract captions, transcripts, metadata, and answers. |
| `LusorAgentTool` | `POST /v1/agent`, `GET /v1/agent/{id}` | Run an autonomous natural-language task on a phone with optional JSON Schema output. |
| `LusorInteractTool` | `POST /v1/interact`, `POST /v1/interact/{id}`, `GET /v1/interact/{id}`, `POST /v1/interact/{id}/stop` | Start, continue, check, and stop multi-turn interactions using `prompt`, JavaScript `page.*` `code`, or 0-based `direct` actions. |

## Install

```bash
pip install -e .
```

This package calls `https://api.lusor.ai/v1/*` directly over `httpx` with `X-Api-Key` authentication and requires only standard published dependencies (`crewai`, `httpx`, `pydantic`).

## Quick start

```python
from crewai import Agent, Crew, Task
from crewai_tools import (
    LusorAgentTool,
    LusorInteractTool,
    LusorScrapeTool,
    LusorSearchTool,
)

# Reads LUSOR_API_KEY from the environment by default.
mobile_researcher = Agent(
    role="Mobile App Researcher",
    goal="Inspect mobile app screens and return verified data",
    backstory="You read real iPhone and Android screens through Lusor.",
    tools=[
        LusorScrapeTool(),
        LusorSearchTool(),
        LusorAgentTool(),
        LusorInteractTool(),
    ],
)

task = Task(
    description="Read app://settings/general/about and report the model and software version.",
    expected_output="JSON containing the phone model and software version.",
    agent=mobile_researcher,
)

crew = Crew(agents=[mobile_researcher], tasks=[task])
print(crew.kickoff())
```

## Interactive targeting

`LusorInteractTool` enforces 0-based targeting across all direct and scripted modes:

- Snapshot refs from `state`: `{"type": "tap", "ref": "e0", "seq": 1}` and `{"type": "fill", "ref": "e0", "seq": 1, "text": "Wi-Fi"}`.
- 0-based declarative selectors: `{"type": "tap", "text": "Search", "index": 0}` and `{"type": "fill", "selector": {"desc": "Search", "index": 0}, "text": "Wi-Fi"}`.
- Visual grounding in `code` turns: `await page.getByDescription("the search icon").tap()`.
- Raw coordinates: `{"type": "tap", "x": 540, "y": 240}`.

Legacy 1-based bare `index` targeting is rejected locally before any network call.

## Security

- Base URL defaults to `https://api.lusor.ai`. Custom base URLs must use `https://`, or `http://` only on loopback hosts (`localhost`, `127.0.0.1`, `::1`).
- HTTP redirects are disabled (`follow_redirects=False`) and 3xx responses fail immediately so `X-Api-Key` never leaks across origins.
- API keys are stored as private attributes, excluded from `model_dump()` and `repr()`, and redacted from error messages.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT. See [LICENSE](LICENSE).
