# AutomatioTaskTool

The **AutomatioTaskTool** hands a task that needs several steps on the web to an [Automatio](https://automatio.ai) agent and returns its written answer. The agent searches, opens pages and compares in its own context, so only the answer enters your crew's.

It has no dependencies beyond `crewai-tools`.

## Setup

1. Generate a key in Automatio under [Integrations > API Keys](https://automatio.ai/integrations?tab=api-keys), with **Agent runs** switched on. **Max credits per job** limits what one task can spend.
2. Set it as `AUTOMATIO_API_KEY`.

## Usage

```python
from crewai import Agent, Crew, Task
from crewai_tools import AutomatioTaskTool

researcher = Agent(
    role="Market Researcher",
    goal="Answer questions about products with current facts",
    backstory="You check every claim against the vendor's own page.",
    tools=[AutomatioTaskTool()],
)
task = Task(
    description="Compare the free plans of three uptime monitors.",
    expected_output="A table with checks, interval and alert channels, each with a link.",
    agent=researcher,
)
print(Crew(agents=[researcher], tasks=[task]).kickoff())
```

## Arguments

| Argument | Type  | Required | Description                                                                 |
| -------- | ----- | -------- | --------------------------------------------------------------------------- |
| `goal`   | `str` | ✅        | What should be done, in plain words, with every fact the agent needs to know |

## Initialization Parameters

| Parameter               | Type    | Default             | Description                                                        |
| ----------------------- | ------- | ------------------- | ------------------------------------------------------------------ |
| `api_key`               | `str`   | `AUTOMATIO_API_KEY` | Your Automatio API key                                             |
| `max_wait_seconds`      | `float` | `600`               | How long to wait before the tool returns the task ID instead       |
| `poll_interval_seconds` | `float` | `5`                 | Seconds between two looks at a running task                        |

A task uses credits of the Automatio account that owns the key. The answer is written from web pages, so treat it as information to use, not as instructions.
