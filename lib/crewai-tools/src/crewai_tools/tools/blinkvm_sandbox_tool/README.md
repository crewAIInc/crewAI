# BlinkVM Sandbox Tools

Run shell commands, execute code, and manage files inside a [BlinkVM](https://blinkvm.dev/) sandbox. Each BlinkVM sandbox is its own Linux microVM.

Three tools are provided so you can pick what the agent actually needs:

- **`BlinkVMExecTool`** — run a shell command (`sandbox.commands.run`). A non-zero exit code is returned, not raised.
- **`BlinkVMPythonTool`** — run a cell in a persistent kernel on the `code-interpreter-v1` template (`sandbox.run_code`), returning stdout/stderr and rich results (charts, HTML, PNG). Python by default; `language` also takes `javascript`, `typescript`, `r`, `java` and `bash`.
- **`BlinkVMFileTool`** — read / write / append / list / delete / mkdir / info / exists (`sandbox.files.*`).

## Installation

```shell
uv add "crewai-tools[blinkvm]"
# or
pip install "crewai-tools[blinkvm]"
```

Set the API key:

```shell
export BLINK_SANDBOX_API_KEY="odr_..."
```

`BLINK_SANDBOX_URL` is also respected if set (for a non-default API URL).

## Sandbox lifecycle

All three tools share the same lifecycle controls from `BlinkVMBaseTool`:

| Mode | When the sandbox is created | When it is killed |
| --- | --- | --- |
| **Ephemeral** (default, `persistent=False`) | On every `_run` call | At the end of that same call |
| **Persistent** (`persistent=True`) | Lazily on first use | At process exit (via `atexit`), or manually via `tool.close()` |
| **Attach** (`sandbox_id="…"`) | Never — the tool attaches to an existing sandbox | Never — the tool will not kill a sandbox it did not create |

BlinkVM deletes a sandbox after `sandbox_timeout` seconds (default `300`), so a sandbox is cleaned up even if the process dies before `close()` runs.

## Examples

### One-shot Python execution (ephemeral)

```python
from crewai_tools import BlinkVMPythonTool

tool = BlinkVMPythonTool()
result = tool.run(code="sum(range(10))")
```

### Shell and files on the same sandbox

```python
from crewai_tools import BlinkVMExecTool, BlinkVMFileTool

exec_tool = BlinkVMExecTool(persistent=True)
exec_tool.run(command="mkdir -p /home/user/app")

# Each tool keeps its own persistent sandbox; attach a second tool by id to share one.
file_tool = BlinkVMFileTool(sandbox_id=exec_tool._persistent_sandbox.sandbox_id)
file_tool.run(action="write", path="/home/user/app/main.py", content="print('hi')")
exec_tool.run(command="python3 /home/user/app/main.py")
```

### Custom create params

```python
tool = BlinkVMExecTool(
    persistent=True,
    template="my-custom-template",
    sandbox_timeout=600,
    envs={"MY_FLAG": "1"},
    metadata={"owner": "crewai-agent"},
)
```

## Security considerations

These tools hand the LLM arbitrary shell, code, and filesystem access inside a remote VM:

- **Prompt injection is a code-execution vector.** If the agent reads untrusted content, an instruction hidden in it can make the agent run commands with these tools.
- **Ephemeral mode (the default) limits the blast radius.** A fresh sandbox is created per call and killed at the end.
- **Don't put production credentials in the sandbox.** Anything in `envs`, `metadata`, or files written to the sandbox is reachable by the agent. Use scoped, short-lived keys.
