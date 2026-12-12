# InstaBox Sandbox Tools

Run shell commands, execute Python, and manage files inside an [InstaBox](https://instabox.sh) cloud sandbox. InstaBox provides isolated cloud microVMs suitable for agent-driven code execution, persistent workspaces, and GPU workloads.

Three tools are provided so you can give an agent only the capabilities it needs:

- **`InstaboxExecTool`** — run a shell command (`client.machines.exec`).
- **`InstaboxPythonTool`** — run a Python script via stdin (`python3 -`) with zero shell-quoting hazards.
- **`InstaboxFileTool`** — read, write, append, list, delete, create directories, inspect metadata, and check existence (`client.files.*` and safe argv commands).

## Installation

```shell
uv add "crewai-tools[instabox]"
# or
pip install "crewai-tools[instabox]"
```

Set your API key:

```shell
export INSTABOX_API_KEY="ibk_..."
```

`INSTABOX_API_URL` is also respected if set (defaults to `https://api.instabox.sh`).

## Sandbox lifecycle

All three tools share the same lifecycle controls from `InstaboxBaseTool`:

| Mode | When the sandbox is created | When it is deleted |
| --- | --- | --- |
| **Ephemeral** (default, `persistent=False`) | On every `_run` call | At the end of that same call |
| **Persistent** (`persistent=True`) | Lazily on first use | At process exit (via `atexit`), or manually via `tool.close()` |
| **Attach** (`sandbox_id="…"`) | Never — attaches to an existing sandbox by ID or name | Never — the tool will not delete a sandbox it did not create |

Ephemeral mode is the safe default: nothing leaks if the agent forgets cleanup. Use persistent mode when you want filesystem state or installed packages to carry across steps. If a persistent or attached sandbox auto-suspends while idle, the tools automatically call `ensure_running()` once and retry the operation.

## Examples

### One-shot Python execution (ephemeral)

```python
from crewai_tools import InstaboxPythonTool

tool = InstaboxPythonTool()
result = tool.run(code="print(sum(range(10)))")
```

### Multi-step shell + filesystem session (persistent)

```python
from crewai_tools import InstaboxExecTool, InstaboxFileTool

exec_tool = InstaboxExecTool(persistent=True)
exec_tool.run(command="pip install httpx -q")

# Share the same sandbox across tools via active_sandbox_id
file_tool = InstaboxFileTool(sandbox_id=exec_tool.active_sandbox_id)
file_tool.run(
    action="write",
    path="/tmp/script.py",
    content="import httpx; print(httpx.__version__)",
)
exec_tool.run(command="python3 /tmp/script.py")
exec_tool.close()
```

### Attach to an existing sandbox

```python
from crewai_tools import InstaboxExecTool

tool = InstaboxExecTool(sandbox_id="m_123456")
result = tool.run(command="ls -la")
```

### Custom sandbox sizing, template, snapshot, or GPU

```python
from crewai_tools import InstaboxExecTool

tool = InstaboxExecTool(
    persistent=True,
    template="universal",
    vcpus=4,
    mem_mib=8192,
    persistent_disk_gib=40,
    auto_suspend_after_seconds=900,
    metadata={"owner": "crewai-agent"},
)
```

## Tool arguments

### `InstaboxExecTool`
- `command: str` — shell command to run (`bash -lc`).
- `cwd: str | None` — working directory.
- `env: dict[str, str] | None` — extra environment variables for this command.
- `timeout: int | None` — seconds (clamped to `1..600`, defaults to `60`).

### `InstaboxPythonTool`
- `code: str` — Python source code to execute.
- `argv: list[str] | None` — command-line arguments passed to the script (`sys.argv[1:]`).
- `env: dict[str, str] | None` — extra environment variables for this run.
- `timeout: int | None` — seconds (clamped to `1..600`, defaults to `60`).

### `InstaboxFileTool`
- `action`: one of `read`, `write`, `append`, `list`, `delete`, `mkdir`, `info`, `exists`.
- `path: str` — target path inside the sandbox (absolute, or relative to HOME).
- `content: str | None` — required for `append`; optional for `write`.
- `binary: bool` — if `True`, `content` is base64 on `write`/`append` and returned as base64 on `read`.
- `mode: str | None` — optional octal permissions (e.g. `"0755"`) for `write` and `mkdir`.
- Init option `max_read_bytes: int` (default `10 * 1024 * 1024`, 10 MiB) — caps single-file reads to avoid buffering arbitrarily large files in memory.

## Security considerations

These tools grant an agent arbitrary shell, Python, and filesystem execution inside a remote sandbox:

- **Prefer ephemeral mode (`persistent=False`)** when ingesting untrusted content so injected commands cannot persist across turns.
- **Avoid seeding long-lived production secrets** into persistent or attached sandboxes reachable from untrusted prompts. Use per-task scoped credentials and short `delete_after_seconds` / `auto_suspend_after_seconds` limits.
- **Keep `api_key` in environment variables** (`INSTABOX_API_KEY`); `InstaboxBaseTool.api_key` uses Pydantic `SecretStr` with `repr=False` to prevent accidental logging.
