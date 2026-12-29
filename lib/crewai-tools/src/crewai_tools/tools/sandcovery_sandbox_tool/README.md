# Sandcovery Sandbox Tools

Run shell commands and manage files inside a [Sandcovery](https://www.sandcovery.com) sandbox. Sandcovery routes each sandbox to one of the sandbox providers it supports, picked by the `slug` you pass.

Two tools are provided:

- **`SandcoveryExecTool`**: run a shell command and get its exit code, stdout and stderr.
- **`SandcoveryFileTool`**: read, write, list or delete files.

## Installation

```shell
uv add "crewai-tools[sandcovery]"
# or
pip install "crewai-tools[sandcovery]"
```

The `sandcovery` package needs Python 3.11.4 or later. Set the API key:

```shell
export SANDCOVERY_API_KEY="..."
```

## Sandbox lifecycle

Both tools share the same lifecycle controls from `SandcoveryBaseTool`:

| Mode | When the sandbox is created | When it is destroyed |
| --- | --- | --- |
| **Per call** (default, `persistent=False`) | On every `_run` call | At the end of that same call |
| **Persistent** (`persistent=True`) | On first use | At process exit, or on `tool.close()` |
| **Attach** (`sandbox_id="..."`) | Never | Never |

Sandcovery also destroys every sandbox at `ttl_seconds` after creation (default `600`), even when the process exits first.

## Example

A persistent tool keeps one sandbox across the agent's calls, so files and installed packages carry over between steps.

```python
from crewai import Agent
from crewai_tools import SandcoveryExecTool

exec_tool = SandcoveryExecTool(slug="sandcovery/2x4", persistent=True)

agent = Agent(
    role="Engineer",
    goal="Write and run Python scripts in a sandbox",
    backstory="You test code in an isolated sandbox before answering.",
    tools=[exec_tool],
)
```

Each tool instance with `persistent=True` keeps its own sandbox. To share one sandbox between tools, create it once with the `sandcovery` client and pass its id as `sandbox_id` to each tool:

```python
from crewai_tools import SandcoveryExecTool, SandcoveryFileTool
from sandcovery import Sandcovery

sandcovery = Sandcovery()
sandbox = sandcovery.sandboxes.create(slug="sandcovery/2x4", ttl_seconds=600)
tools = [
    SandcoveryExecTool(sandbox_id=sandbox.id),
    SandcoveryFileTool(sandbox_id=sandbox.id),
]
```
