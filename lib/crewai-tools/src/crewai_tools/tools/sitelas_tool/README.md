# Sitelas Tools

## Description

[Sitelas](https://sitelas.com) builds and runs real websites for small businesses. These tools give a crew a website skill: create a site from a template, ask the Sitelas assistant to change it in plain words, and read the contact, quote and booking requests visitors send.

| Tool | What it does |
| --- | --- |
| `SitelasListSitesTool` | The websites on the account (id, subdomain, published or not, URL) |
| `SitelasListTemplatesTool` | The template catalogue |
| `SitelasCreateSiteTool` | A new draft site from a template. Not published |
| `SitelasAskAssistantTool` | Change a site in plain words: copy, pages, sections, images, theme, SEO |
| `SitelasGetRequestTool` | The status and reply of an assistant request still running |
| `SitelasListSubmissionsTool` | Contact, quote and booking requests visitors sent |

The assistant never publishes: its changes wait for the site owner's approval. It runs on the owner's Sitelas AI credits.

## Installation

No extra packages: the tools use `requests`. Create an API key at sitelas.com → Dashboard → Account → API keys (read & write to create and change sites; read only is enough for listing sites and submissions):

```shell
export SITELAS_API_KEY=stl_pat_...
```

## Example

```python
from crewai import Agent, Task, Crew
from crewai_tools import SitelasAskAssistantTool, SitelasGetRequestTool, SitelasListSitesTool

web = Agent(
    role="Web designer",
    goal="Keep the business website up to date",
    backstory="You run the company's Sitelas website.",
    tools=[SitelasListSitesTool(), SitelasAskAssistantTool(), SitelasGetRequestTool()],
)
task = Task(
    description="Add an FAQ 'Do you offer free roof inspections?' (answer: yes) to the home page.",
    expected_output="What changed and the preview URL.",
    agent=web,
)
Crew(agents=[web], tasks=[task]).kickoff()
```

## Arguments

- `api_key`: the Sitelas API key, instead of `SITELAS_API_KEY`.
- `base_url`: defaults to `https://sitelas.com` (or `SITELAS_BASE_URL`).
- `SitelasAskAssistantTool(wait_seconds=600)`: how long to wait for the assistant before returning status `working` and an id for `SitelasGetRequestTool`.

API errors come back as a `ToolFailure` (rate limits and outages marked `retryable`).
