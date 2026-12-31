# Daytona Sandbox Tools

Run shell commands, execute Python, and manage files inside a [Daytona](https://www.daytona.com/) sandbox. Daytona provides isolated, ephemeral compute environments suitable for agent-driven code execution.

Three tools are provided so you can pick what the agent actually needs:

- **`DaytonaExecTool`** — run a shell command (`sandbox.process.run`).
- **`DaytonaPythonTool`** — run a Python script (`python3 -c` in `sandbox.process.run`).
- **`DaytonaFileTool`** — read / write / list / delete files (`sandbox.fs.*`).

The tools use Daytona v2. See [Upgrading from Daytona v0](#upgrading-from-daytona-v0) if you used an earlier release.

## Installation

```shell
uv add "crewai-tools[daytona]"
# or
pip install "crewai-tools[daytona]"
```

Set the API key:

```shell
export DAYTONA_API_KEY="..."
```

The key needs the `read:sandboxes`, `write:sandboxes` and `delete:sandboxes` permissions.

`DAYTONA_TARGET` selects the [region](https://www.daytona.com/docs/regions) if set, for example `us` or `eu`. `DAYTONA_API_URL` is not supported: Daytona v2 runs only on Daytona Cloud. For the same reason, a `DAYTONA_V2_API_URL` that names another server raises an error.

## Sandbox lifecycle

All three tools share the same lifecycle controls from `DaytonaBaseTool`:

| Mode | When the sandbox is created | When it is deleted |
| --- | --- | --- |
| **Ephemeral** (default, `persistent=False`) | On every `_run` call | At the end of that same call |
| **Persistent** (`persistent=True`) | Lazily on first use | At process exit, or manually via `tool.close()` |
| **Attach** (`sandbox_id="…"`) | Never — the tool attaches to an existing sandbox | Never — the tool will not delete a sandbox it did not create |

Ephemeral mode is the safe default: nothing leaks if the agent forgets to clean up. Use persistent mode when you want filesystem state or installed packages to carry across steps — this is typical when pairing `DaytonaFileTool` with `DaytonaExecTool`.

Two limits apply to every sandbox the tools create:

- **Lifetime.** Daytona deletes the sandbox after an hour without activity (a running command is activity) and a day after its start. This also removes a sandbox left behind by a killed process. If a persistent sandbox is gone, the next call logs a warning and creates a new, empty one. Set `lifecycle_policy` in `create_params` to change the limits.
- **Start.** A new sandbox waits while Daytona has no free capacity. If it does not start within `sandbox_timeout` (60 seconds by default), the tool deletes it and raises an error.

## Examples

### One-shot Python execution (ephemeral)

```python
from crewai_tools import DaytonaPythonTool

tool = DaytonaPythonTool()
result = tool.run(code="print(sum(range(10)))")
```

### Multi-step shell session (persistent)

```python
from crewai_tools import DaytonaExecTool, DaytonaFileTool

# Each tool with persistent=True keeps its OWN sandbox. To share the *same*
# sandbox across two tools, create and use the first tool, then read its
# `active_sandbox_id` and pass it to the second:
exec_tool = DaytonaExecTool(persistent=True)
exec_tool.run(command="pip install httpx")
file_tool = DaytonaFileTool(sandbox_id=exec_tool.active_sandbox_id)
```

### Attach to an existing sandbox

```python
from crewai_tools import DaytonaExecTool

tool = DaytonaExecTool(sandbox_id="my-long-lived-sandbox")
```

`sandbox_id` takes the id or the name of the sandbox. If several sandboxes have that name, the tool uses the newest one.

### Custom create params

Pass the keyword arguments of Daytona's [`create()`](https://www.daytona.com/docs/linux-sandboxes) via `create_params`:

```python
tool = DaytonaExecTool(
    persistent=True,
    create_params={
        "env": {"MY_FLAG": "1"},
        "labels": {"owner": "crewai-agent"},
        "lifecycle_policy": {"timeout_seconds": 7200, "on_timeout": "delete"},
    },
)
```

The default sandbox runs as `root`. If the agent should not be able to change system files, set `user` in `create_params`, for example to `"agent"`.

### Preinstalled packages

The default image has Python 3.12 and `pip`, but no Node.js and no packages such as pandas. Build an image with the packages your agent needs once, then use it by name:

```python
from crewai_tools import DaytonaPythonTool
from daytona import Daytona
from daytona.v2 import ImageBuilder

images = Daytona().v2.images
image = images.build(
    ImageBuilder.debian_slim("3.12").pip_install("pandas"), name="crew-data"
)
images.get(image.id, wait="ready")

tool = DaytonaPythonTool(create_params={"image": "crew-data"})
```

## Tool arguments

### `DaytonaExecTool`
- `command: str` — shell command to run.
- `cwd: str | None` — working directory.
- `env: dict[str, str] | None` — extra env vars for this command.
- `timeout: int | None` — seconds the command may run before it is killed. Defaults to 600; 0 means no limit.

### `DaytonaPythonTool`
- `code: str` — Python source to execute.
- `argv: list[str] | None` — arguments of the script, available in `sys.argv[1:]`.
- `env: dict[str, str] | None` — extra env vars for this run.
- `timeout: int | None` — seconds the code may run before it is killed. Defaults to 600; 0 means no limit.

Both tools return `exit_code`, `result` (stdout and stderr combined) and `reason`, which is `exited`, `timed_out` or another way the process ended. `exit_code` is `None` if the process was killed.

### `DaytonaFileTool`
- `action`: one of `read`, `write`, `append`, `list`, `delete`, `mkdir`, `info`, `exists`, `move`, `find`, `search`, `chmod`, `replace`.
- `path: str | None` — path inside the sandbox. A relative path starts at the sandbox's working directory. Required for all actions except `replace`.
- `content: str | None` — required for `append`; optional for `write`.
- `binary: bool` — if `True`, `content` is base64 on write / returned as base64 on read.
- `recursive: bool` — for `delete`, removes directories recursively.
- `mode: str | None` — for `mkdir` (defaults to `"0755"`) or for `chmod` (e.g. `"755"`).
- `destination: str | None` — required for `move`.
- `pattern: str | None` — required for `find` (content grep), `search` (filename glob), and `replace`.
- `replacement: str | None` — required for `replace`.
- `paths: list[str] | None` — required for `replace`; list of files to operate on.
- `owner: str | None` / `group: str | None` — for `chmod`. Pass at least one of `mode`, `owner`, or `group`.

## Upgrading from Daytona v0

Earlier releases of these tools used Daytona v0. Your API key works on both versions. What changes:

| Daytona v0 | Daytona v2 |
| --- | --- |
| `api_url`, `DAYTONA_API_URL` | The URL of another server raises an error. For your own Daytona server, stay on a `crewai-tools` release that installs `daytona` 0.x. |
| `sandbox_id` of a v0 sandbox | Raises an error: v0 sandboxes are not available in v2. Create a new one. |
| `snapshot`, `env_vars`, `os_user` in `create_params` | Still accepted. In v2 they are called `image`, `env` and `user`. `snapshot` must name an image that was pulled or built on v2. |
| Snapshots created on v0 | Daytona copies them to v2 as images, but these could not be started yet when this was written: the tools raise `ImageNotFoundError`. [Pull](https://www.daytona.com/docs/images#pull-images) or [build](https://www.daytona.com/docs/images#build-images) the image on v2 instead. |
| `auto_stop_interval` in `create_params` | Still works, but Daytona deletes the idle sandbox instead of stopping it. |
| `auto_delete_interval`, `auto_archive_interval`, `ephemeral`, `public`, `network_block_all`, `network_allow_list` in `create_params` | Raise an error that says what to use instead. |
| `artifacts` in the results | Removed. Charts from matplotlib are no longer collected: save them to a file instead. |
| A command without `timeout` stopped after 10 seconds | It stops after 600 seconds. |
| The default sandbox has Node.js and packages such as pandas, and runs as `daytona` in `/home/daytona` | It has neither, and runs as `root` in `/root`. See [Preinstalled packages](#preinstalled-packages). |
