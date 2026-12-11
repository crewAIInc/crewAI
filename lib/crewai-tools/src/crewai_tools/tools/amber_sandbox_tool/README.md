# Amber Sandbox Tool

`AmberSandboxTool` runs Python and shell commands and reads or writes UTF-8 files in an Amber microVM. Use one tool instance for the agent's work so its files and Python state carry across calls.

## Install

Run `pip install 'crewai-tools[amber]'` and set `AMBER_API_KEY` or use an existing Amber CLI login.

## Use

```python
from crewai_tools import AmberSandboxTool

with AmberSandboxTool() as tool:
    tool.run(action="python", code="numbers = [3, 5, 8]")
    result = tool.run(action="python", code="print(sum(numbers))")
    print(result["stdout"])
```

Pass the same tool instance in an agent's `tools` list. The available operations are:

- `python` takes `code`. Use `print` for output. Each call starts a fresh interpreter and saves serializable Python globals after a successful run. Open files, running threads, and other live resources need to be recreated on each call.
- `shell` takes `command` and evaluates it with the guest shell.
- `read_file` takes an absolute guest `path` and returns its text.
- `write_file` takes an absolute guest `path` and UTF-8 `content`. Create the parent directory first.

New sandboxes start on first use with egress disabled and a one-hour lease by default. Set `network="public"` for internet access, such as when installing packages with pip. Use `size` and `template` to choose the compute size and guest template.

The context manager deletes an owned sandbox on exit. Call `close()` when managing lifetime yourself. Use `AmberSandboxTool(sandbox_id=...)` to attach to an existing sandbox. Closing an attached tool removes its private Python state and releases its client. The attached sandbox stays available.
